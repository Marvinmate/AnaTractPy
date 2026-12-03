"""Build the reference from the installed command entry points and source signatures."""
import ast
import os
from importlib.metadata import distribution
from pathlib import Path
import subprocess
import sys
import tomllib

from docutils import nodes
from docutils.parsers.rst import Directive

ROOT = Path(__file__).resolve().parents[3]


def heading(text, key):
    section = nodes.section(ids=[nodes.make_id(key)])
    section += nodes.title(text=text)
    return section


class Commands(Directive):
    def run(self):
        spec = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
        package = distribution(spec['name'])
        actual = {ep.name: ep.value for ep in package.entry_points if ep.group == 'console_scripts'}
        if package.version != spec['version'] or actual != spec['scripts']:
            raise RuntimeError('Install a wheel or local distribution matching this source revision.')
        sections = []
        for command in sorted(actual):
            section = heading(command, command)
            # Call the console entry point from this interpreter's installed distribution.
            snippet = ('import sys; from importlib.metadata import distribution; '
                       'name=sys.argv.pop(1); sys.argv[0]=name; '
                       'ep=next(x for x in distribution("anatractpy").entry_points '
                       'if x.group=="console_scripts" and x.name==name); sys.exit(ep.load()())')
            output = subprocess.check_output([sys.executable, '-c', snippet, command, '--help'],
                                             text=True, env={**os.environ, 'COLUMNS': '88'})
            section += nodes.literal_block(text=output.rstrip())
            sections.append(section)
        return sections


class Api(Directive):
    def run(self):
        source = ROOT / 'src'
        result = []
        for path in sorted((source / 'anatractpy').rglob('*.py')):
            if path.name.startswith('_'):
                continue
            module = '.'.join(path.relative_to(source).with_suffix('').parts)
            tree = ast.parse(path.read_text(encoding='utf-8'))
            entries = [item for item in tree.body if isinstance(item, (ast.FunctionDef, ast.ClassDef))
                       and not item.name.startswith('_')]
            if not entries:
                continue
            block = heading(module, module)
            if ast.get_docstring(tree):
                block += nodes.paragraph(text=ast.get_docstring(tree))
            for element in entries:
                items = [(element.name, element)]
                if isinstance(element, ast.ClassDef):
                    items += [(element.name + '.' + child.name, child) for child in element.body
                              if isinstance(child, ast.FunctionDef) and not child.name.startswith('_')]
                for name, item in items:
                    signature = name
                    if isinstance(item, ast.FunctionDef):
                        signature += '(' + ast.unparse(item.args) + ')'
                        if item.returns is not None:
                            signature += ' -> ' + ast.unparse(item.returns)
                    else:
                        signature = 'class ' + name
                    part = heading(name, module + '.' + name)
                    part += nodes.literal_block(text=signature)
                    if ast.get_docstring(item):
                        part += nodes.paragraph(text=ast.get_docstring(item))
                    block += part
            result.append(block)
        return result


def setup(app):
    app.add_directive('anatractpy-commands', Commands)
    app.add_directive('anatractpy-api', Api)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
