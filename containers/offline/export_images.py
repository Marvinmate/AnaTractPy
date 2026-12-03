#!/usr/bin/env python3
"""Export or verify the two AnaTractPy 0.6 OCI images without a registry."""
import argparse
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tarfile
from urllib.parse import quote, urlencode

HERE = Path(__file__).resolve().parent
TARGETS = json.loads((HERE / "images.json").read_text())
BLOCK = 2**20
SUPPORT = ("images.json", "export_images.py", "README.md", "Apptainer.def", "MNE.Apptainer.def")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(BLOCK), b""):
            result.update(chunk)
    return result.hexdigest()


class LocalEngine(http.client.HTTPConnection):
    def __init__(self):
        host = os.environ.get("DOCKER_HOST") or subprocess.check_output(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True).strip()
        require(host.startswith("unix:///"), "A local Docker Unix socket is required")
        super().__init__("localhost", timeout=15)
        self.endpoint = host
        self.socket_path = host.removeprefix("unix://")

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.socket_path)

    def read_json(self, uri):
        self.request("GET", uri)
        response = self.getresponse()
        raw = response.read()
        require(response.status == 200, f"Docker GET {uri} returned {response.status}")
        return json.loads(raw)


def inspect(engine):
    version = engine.read_json("/version")
    base = "/v" + version["ApiVersion"]
    found = {}
    for role, target in TARGETS.items():
        tag = target["tag"]
        query = urlencode({"manifests":"true", "filters":json.dumps({"reference":[tag]})})
        images = engine.read_json(base + "/images/json?" + query)
        require(len(images) == 1, f"Expected one locally tagged image for {tag}")
        manifests = [m for m in images[0].get("Manifests", []) if m.get("Kind") == "image"]
        require(len(manifests) == 1, f"Expected one OCI image platform for {tag}")
        manifest = manifests[0]
        detail = engine.read_json(base + "/images/" + quote(tag, safe="") + "/json")
        require(manifest.get("Available") is True, f"Some OCI content is missing locally: {tag}")
        desc = manifest["Descriptor"]
        require(desc["digest"] == target["oci_image_manifest_digest"] == detail["Descriptor"]["digest"],
                f"Published OCI manifest differs: {tag}")
        require(desc.get("annotations", {}).get("config.digest") == target["oci_image_config_digest"],
                f"Published OCI config differs: {tag}")
        require(detail["Os"] + "/" + detail["Architecture"] == target["platform"], f"Wrong platform: {tag}")
        require(manifest["Size"]["Content"] == target["docker_image_inspect_size_bytes"],
                f"Locally available bytes differ from the image lock: {tag}")
        found[role] = dict(tag=tag, manifest=desc["digest"], config=target["oci_image_config_digest"],
                           available=manifest["Available"], content_bytes=manifest["Size"]["Content"],
                           unpacked_bytes=manifest["ImageData"]["Size"]["Unpacked"],
                           docker_bytes=manifest["Size"]["Total"], diff_ids=detail["RootFS"]["Layers"],
                           manifest_bytes=desc["size"])
    common = set(found["science"]["diff_ids"]) & set(found["mne"]["diff_ids"])
    require(not common, "The two archives would duplicate at least one of their release layers")
    return {"docker_version":version["Version"], "docker_api":version["ApiVersion"], "images":found,
            "common_diff_ids":sorted(common), "content_bytes":sum(x["content_bytes"] for x in found.values())}


class HashReader:
    def __init__(self, source):
        self.source = source
        self.hash = hashlib.sha256()
        self.size = 0
        self.tail = b""

    def read(self, size):
        data = self.source.read(size)
        self.hash.update(data)
        self.size += len(data)
        if data:
            self.tail = (self.tail + data[-1024:])[-1024:]
        return data


def verify_archive(path, target):
    """Scan once, hash every raw OCI blob and check the Docker and OCI tag graphs."""
    manifest_id = target["oci_image_manifest_digest"]
    config_id = target["oci_image_config_digest"]
    metadata = {}
    blobs = {}
    names = set()
    with path.open("rb") as source:
        reader = HashReader(source)
        with tarfile.open(fileobj=reader, mode="r|", bufsize=BLOCK) as archive:
            for member in archive:
                name = member.name.removeprefix("./")
                if member.isdir():
                    continue
                require(member.isfile() and name not in names, f"Unexpected or duplicate archive member: {name}")
                names.add(name)
                stream = archive.extractfile(member)
                match = re.fullmatch(r"blobs/sha256/([0-9a-f]{64})", name)
                if not match:
                    require(name in ("index.json","manifest.json","oci-layout","repositories") and member.size < 4*BLOCK,
                            f"Unexpected OCI metadata: {name}")
                    metadata[name] = json.load(stream)
                    continue
                key = "sha256:" + match.group(1)
                h = hashlib.sha256()
                if key in (manifest_id, config_id):
                    require(member.size < 4*BLOCK, "Image manifest or config exceeds the expected metadata size")
                    data = stream.read()
                    h.update(data)
                    metadata[key] = json.loads(data)
                else:
                    for chunk in iter(lambda: stream.read(BLOCK), b""):
                        h.update(chunk)
                require(h.hexdigest() == match.group(1), f"Corrupt blob: {key}")
                blobs[key] = member.size
        while reader.read(BLOCK):
            pass
    require(reader.size == path.stat().st_size and reader.tail == b"\0"*1024, "Incomplete TAR trailer")
    require(metadata["oci-layout"]["imageLayoutVersion"] == "1.0.0", "Unknown OCI layout")
    index = metadata["index.json"]["manifests"]
    require(len(index) == 1 and index[0]["digest"] == manifest_id and index[0]["size"] == blobs[manifest_id],
            "OCI index does not reference the frozen release manifest")
    m = metadata[manifest_id]
    require(m["schemaVersion"] == 2 and m["config"]["digest"] == config_id, "Unexpected OCI config descriptor")
    layer_ids = [d["digest"] for d in m["layers"]]
    for desc in [m["config"], *m["layers"]]:
        require(blobs.get(desc["digest"]) == desc["size"], f"Missing blob or descriptor size mismatch: {desc['digest']}")
    require(set(blobs) == {manifest_id, config_id, *layer_ids}, "Additional unreferenced blobs in image")
    cfg = metadata[config_id]
    require(cfg["os"] + "/" + cfg["architecture"] == target["platform"], "Unexpected config platform")
    diff_ids = cfg["rootfs"]["diff_ids"]
    require(len(diff_ids) == len(layer_ids), "Layer and diff ID counts differ")
    docker = metadata["manifest.json"]
    require(len(docker) == 1, "Expected one Docker-compatible entry")
    entry = docker[0]
    norm = lambda tag: tag.removeprefix("docker.io/library/").removeprefix("index.docker.io/library/")
    require({norm(t) for t in entry["RepoTags"]} == {target["tag"]}, "Docker tag differs from release")
    blobpath = lambda digest: "blobs/" + digest.replace(":", "/")
    require(entry["Config"] == blobpath(config_id) and entry["Layers"] == list(map(blobpath, layer_ids)),
            "Docker compatibility manifest differs from the OCI graph")
    return dict(archive=path.name, archive_bytes=reader.size, sha256=reader.hash.hexdigest(),
                manifest=manifest_id, config=config_id, layers=layer_ids, diff_ids=diff_ids, blobs=blobs)


def verify_set(directory):
    archives = {role:verify_archive(directory / t["archive"], t) for role,t in TARGETS.items()}
    require(not (set(archives["science"]["layers"]) & set(archives["mne"]["layers"])), "Duplicate release layers")
    return archives


def verify(directory):
    files = {t["archive"] for t in TARGETS.values()} | set(SUPPORT) | {"VERIFICATION.json"}
    sums = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        expected,name = line.split("  ",1)
        require(name in files and name not in sums and re.fullmatch("[0-9a-f]{64}",expected), "Invalid SHA256SUMS")
        sums[name] = expected
    require(set(sums) == files, "Incomplete SHA256SUMS")
    archives = verify_set(directory)
    observed = {a["archive"]:a["sha256"] for a in archives.values()}
    for name, expected in sums.items():
        actual = observed.get(name) or sha(directory / name)
        require(actual == expected, f"SHA256SUMS mismatch: {name}")
    require(archives == json.loads((directory / "VERIFICATION.json").read_text())["archives"], "Verification record differs")
    return archives


def fsync_path(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def export(engine, destination):
    local = inspect(engine)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = destination.parent / ("." + destination.name + ".incomplet")
    lock = destination.parent / ("." + destination.name + ".verrou")
    with lock.open("a") as owned:
        fcntl.flock(owned, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists():
            verify(destination)
            return "Existing delivery verified"
        marker = stage / "images.json"
        if stage.exists():
            require(stage.is_dir() and not stage.is_symlink() and marker.is_file() and
                    json.loads(marker.read_text()) == TARGETS, "Working directory is not owned by this export")
        else:
            stage.mkdir(mode=0o700)
            write_json(marker,TARGETS)
        remaining = sum(local["images"][role]["content_bytes"] + 4*BLOCK
                        for role,t in TARGETS.items() if not (stage/t["archive"]).exists())
        # A killed save may leave one partial TAR; its size is reclaimable on this retry.
        reclaimable = sum((stage/t["archive"]).with_suffix(".tar.part").stat().st_size
                          for t in TARGETS.values() if (stage/t["archive"]).with_suffix(".tar.part").is_file())
        require(shutil.disk_usage(stage).free + reclaimable >= remaining, "Insufficient space for both remaining archives")
        archives = {}
        for role,t in TARGETS.items():
            require(sha(HERE / t["recipe"]) == t["recipe_sha256"], "Apptainer recipe differs from release")
            completed = stage / t["archive"]
            if not completed.exists():
                pending = completed.with_suffix(".tar.part")
                pending.unlink(missing_ok=True)
                needed = local["images"][role]["content_bytes"] + 4*BLOCK
                require(shutil.disk_usage(stage).free >= needed, f"Insufficient destination space for {role}")
                print("Saving local image",t["tag"],flush=True)
                try:
                    subprocess.run(["docker","--host",engine.endpoint,"image","save","--output",str(pending),t["tag"]],check=True)
                    checked = verify_archive(pending,t)
                    fsync_path(pending)
                    os.replace(pending,completed)
                    fsync_path(stage)
                    checked["archive"] = completed.name
                except BaseException:
                    pending.unlink(missing_ok=True)
                    raise
            else:
                print("Verifying existing local archive",completed.name,flush=True)
                checked = verify_archive(completed,t)
            require(checked["diff_ids"] == local["images"][role]["diff_ids"],"Saved layers differ from local engine")
            archives[role] = checked
        require(not (set(archives["science"]["layers"]) & set(archives["mne"]["layers"])), "Duplicate archived layers")
        for name in SUPPORT:
            shutil.copyfile(HERE / name,stage / name)
        write_json(stage/"VERIFICATION.json", {"images":local,"archives":archives})
        checks = {a["archive"]:a["sha256"] for a in archives.values()}
        checks.update({n:sha(stage/n) for n in [*SUPPORT,"VERIFICATION.json"]})
        (stage/"SHA256SUMS").write_text("".join(f"{v}  {n}\n" for n,v in sorted(checks.items())))
        for n in (*SUPPORT,"VERIFICATION.json","SHA256SUMS"):
            fsync_path(stage/n)
        fsync_path(stage)
        stage.rename(destination)
        fsync_path(destination.parent)
    return "Verified delivery published"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action",required=True)
    cmd.add_parser("inspect")
    for name in ("export","verify"):
        cmd.add_parser(name).add_argument("directory",type=Path)
    args = p.parse_args()
    if args.action == "verify":
        result = verify(args.directory.resolve())
        print("Verified",", ".join(x["archive"] for x in result.values()))
        return
    engine = LocalEngine()
    try:
        if args.action == "inspect":
            print(json.dumps(inspect(engine),indent=2))
        else:
            print(export(engine,args.directory.resolve()))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
