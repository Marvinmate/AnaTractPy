"""Capture MRview in virtual X or render the same physical camera with CPU Agg."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

from .products import (COLORS, FA_LABELS, LEGACY_COLORS, LEGACY_FA_LABELS,
                       LEVELS, raw_tck, vertices)

METHODS = ('Consensus_Geomean','Consensus_Centroid','Population_Mean_Stratified','Population_Mean_FA')
CYAN = (42,218,236)
FOCUS = np.array([0.,-22.,18.])
FOV = 205.
SIZE = 510


def fa_palette(folder):
    """Select the legend by the actual class files, not by the software version."""
    folder = Path(folder)
    matches = []
    for colors, labels in ((COLORS,FA_LABELS),(LEGACY_COLORS,LEGACY_FA_LABELS)):
        if all({p.name for p in (folder/'classes').glob(f'Population_Mean_FA_{t}_*.tck')}
               == {f'Population_Mean_FA_{t}_{label}.tck' for label in colors}
               for t in LEVELS):
            matches.append((colors,labels))
    if len(matches) != 1:
        raise ValueError(f'Incomplete or mixed FA class layout: {folder}; reclassify first')
    colors,labels = matches[0]
    report = folder/'distribution.json'
    if report.is_file():
        distribution = json.loads(report.read_text())
        if any(set(distribution[str(t)]['classes']) != set(colors) for t in LEVELS):
            raise ValueError(f'FA class layout disagrees with distribution: {folder}')
    return colors,labels


def layers(folder,method,t):
    stem = 'Population_Mean' if method==METHODS[2] else method
    path = folder/f'{stem}_{t}.tck'
    _, ends = raw_tck(path)
    if method==METHODS[3]:
        colors,_ = fa_palette(folder)
        tracks = [(path.parent/'classes'/f'{path.stem}_{label}.tck',color) for label,color in colors.items()]
    else:
        return ([(path,CYAN)] if len(ends) else []), len(ends)
    counts = [len(raw_tck(p)[1]) for p,c in tracks]
    if sum(counts) != len(ends):
        raise ValueError(f'FA class counts do not match the full tractogram: {path}')
    return [(p,c) for (p,c),n in zip(tracks,counts) if n],len(ends)


def panel_title(method, level, tracks, count):
    title = f'{method}   {level}%'
    if method == 'Population_Mean_FA' and count > 0 and len(tracks) == 1:
        path, color = tracks[0]
        if color == COLORS['white'] and len(raw_tck(path)[1]) == count:
            return title + '   FA data missing'
    return title


def mrview(ref,plane,tracks):
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ['xvfb-run','-a','-s','-screen 0 1024x768x24', 'mrview',str(ref),
               '-mode','1','-plane',str(plane),'-lock','1','-focus','0,-22,18','-target','0,-22,18',
               '-fov','205','-intensity_range','0,161','-size',f'{SIZE},{SIZE}','-noannotations']
        for p,col in tracks:
            cmd.extend(['-tractography.load',str(p),'-tractography.geometry','lines','-tractography.thickness','0',
                        '-tractography.opacity','0.8','-tractography.slab','-1','-tractography.lighting','1',
                        '-tractography.colour',','.join(map(str,col))])
        cmd.extend(['-capture.folder',tmp,'-capture.prefix','tile','-capture.grab','-exit'])
        subprocess.run(cmd,check=True,timeout=120,env={**os.environ,'LIBGL_ALWAYS_SOFTWARE':'1'},
                       stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        with Image.open(next(Path(tmp).glob('tile*.png'))) as im:
            return im.convert('RGB').resize((SIZE,SIZE))


def background_slice(image,plane):
    x,y = [(1,2),(0,2),(0,1)][plane]
    xx,yy = np.meshgrid(np.linspace(FOV/2,-FOV/2,SIZE),np.linspace(FOV/2,-FOV/2,SIZE))
    if plane==0:
        xx = -xx
    world = np.broadcast_to(FOCUS,(SIZE,SIZE,3)).copy()
    world[:,:,x] += xx
    world[:,:,y] += yy
    coords = nib.affines.apply_affine(np.linalg.inv(image.affine),world).reshape(-1,3)
    return map_coordinates(image.get_fdata(dtype=np.float32),coords.T,order=1,mode='constant').reshape(SIZE,SIZE)


def offscreen(background,plane,tracks):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    x,y = [(1,2),(0,2),(0,1)][plane]
    fig = Figure(figsize=(SIZE/100,SIZE/100),dpi=100,facecolor='black')
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0,0,1,1])
    ext = [-FOV/2,FOV/2,-FOV/2,FOV/2]
    ax.imshow(background,cmap='gray',vmin=0,vmax=161,extent=ext,origin='upper')
    ax.set_axis_off()
    # Draw bounded vertex batches straight to Agg; tangent shading approximates line lighting.
    canvas.draw()
    for file,rgb in tracks:
        raw,ends = raw_tck(file)
        for first in range(0,len(ends),256):
            group = [vertices(raw,ends,i) for i in range(first,min(len(ends),first+256))]
            a,b = (np.concatenate([p[sl] for p in group]) for sl in (slice(None,-1),slice(1,None)))
            delta = b-a
            tangent = delta[:,plane]/np.maximum(np.linalg.norm(delta,axis=1),1e-8)
            light = .45+.55*np.sqrt(np.maximum(0,1-tangent*tangent))
            pts = np.stack([a[:,[x,y]],b[:,[x,y]]],axis=1)-FOCUS[[x,y]]
            if plane!=0:
                pts[:,:,0] *= -1
            lines = LineCollection(pts,colors=light[:,None]*np.array(rgb)[None,:]/255,alpha=.8,linewidths=.5)
            lines.set_transform(ax.transData)
            lines.draw(canvas.get_renderer())
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[:,:,:3].copy())


def render(root, ref):
    render_products({method: root/method for method in METHODS}, ref, root/'figures')


def render_products(inputs, ref, folder):
    from matplotlib import font_manager
    folder.mkdir()
    font = ImageFont.truetype(font_manager.findfont('DejaVu Sans'),22)
    image = nib.load(ref)
    use_mrview = bool(shutil.which('mrview') and shutil.which('xvfb-run'))
    reason = None
    colors,labels = fa_palette(inputs[METHODS[3]])
    panels = {(method,t): layers(inputs[method],method,t) for method in METHODS for t in LEVELS}
    titles = {key: panel_title(*key, *data) for key, data in panels.items()}
    for plane,name in enumerate(('sagittal','coronal','axial')):
        background = None
        # If the display fails mid-board, redraw the entire board with one renderer.
        while True:
            board = Image.new('RGB',(3*SIZE,4*(SIZE+56)+95),'black')
            draw = ImageDraw.Draw(board)
            try:
                if not use_mrview and background is None:
                    background = background_slice(image,plane)
                for r,method in enumerate(METHODS):
                    for c,t in enumerate(LEVELS):
                        tracks,count = panels[method,t]
                        tile = mrview(ref,plane,tracks) if use_mrview else offscreen(background,plane,tracks)
                        top = r*(SIZE+56)+30
                        board.paste(tile,(c*SIZE,top))
                        draw.text((c*SIZE+10,top-29),titles[method,t],font=font,fill='white')
                        draw.text((c*SIZE+10,top+SIZE),f'{count:,} streamlines',font=font,fill='white')
                break
            except Exception as exc:
                if not use_mrview:
                    raise
                reason = repr(exc)
                use_mrview = False
        # Fit every legend entry into its slot; six entries include the missing class.
        slot = board.width//len(colors)
        legend_size = 22
        legend_font = font
        while max(draw.textlength(label,font=legend_font) for label in labels) > slot-44:
            legend_size -= 1
            legend_font = ImageFont.truetype(font_manager.findfont('DejaVu Sans'),legend_size)
        for j,(color,label) in enumerate(zip(colors,labels,strict=True)):
            left = 12+j*slot
            top = board.height-53
            draw.rectangle([left,top,left+24,top+24],fill=colors[color])
            draw.text((left+32,top),label,font=legend_font,fill='white')
        board.save(folder/f'Cohort_THALtoBRAIN_{name}.png')
        (folder/f'{name}.json').write_text(json.dumps(dict(renderer='MRview+Xvfb' if use_mrview else 'CPU Agg',
                focus_ras_mm=FOCUS.tolist(), fov_mm=FOV, lighting=True, virtual_display_error=reason,
                fa_legend=[dict(label=label,rgb=colors[color]) for color,label in zip(colors,labels,strict=True)])))
