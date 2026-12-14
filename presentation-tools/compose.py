"""Compose and verify the two fixed C/200 comparisons from retained evidence.

No model, tracker, renderer or benchmark is invoked. Python 3.12, OpenCV,
NumPy, Pillow and the macOS Avenir Next and Menlo font collections.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import PIL
from PIL import GifImagePlugin, Image, ImageChops, ImageColor, ImageDraw, ImageFont

INDEX = '176b561673cb2002b9ce0980048c1fb0b579a3f30af9f5c85926141d6a5751f5'
PROTOCOL = '3de19c1e00649a637861369a5e479a1d5090a4dc87a82ac51c0bc0589f04e445'
SIZE = (1232, 680)
X = (24, 424, 824)
TOP = 130
PANEL = (384, 216)
FONTS = Path('/System/Library/Fonts')
INK, MUTED, LINE = '#112D42', '#456175', '#DCE6EC'
TEAL, BLUE, RED = '#00796C', '#235FAC', '#B53151'
AMBER, GOLD, AQUA = '#A35509', '#FFBD51', '#79E2D2'
WHITE, PALE = '#FFFFFF', '#F1F6F8'
def sha(b):
    return hashlib.sha256(b).hexdigest()

def require(value, label):
    if not value:
        raise ValueError(label)

def timing(i, partial):
    # The durations include the usual 50 ms presentation time.
    if 40 <= i <= 42: return 700
    if 100 <= i <= 117: return 130
    if i == 0: return 450
    if i in (43, 118): return 250
    if i == 179: return 350
    return 230 if partial else 50

@lru_cache(None)
def face(size, weight):
    name = 'Menlo.ttc' if weight == 'mono' else 'Avenir Next.ttc'
    return ImageFont.truetype(str(FONTS / name), size, index={'bold':0, 'demi':2, 'medium':5, 'mono':0}[weight])

def text(draw, x, y, label, color=INK, size=22, weight='demi', anchor='lm'):
    font = face(size, weight)
    draw.text((x,y), label, font=font, fill=color, anchor=anchor)

def load(root, log):
    hashes = json.loads((root/'artifact-hashes.json').read_text())
    def checked(name):
        path=root/name
        tag=sha(path.read_bytes())
        require(hashes[name] == tag, name)
        log['inputs'][name]=tag
        return path
    require(sha(checked('C200.json').read_bytes()) == INDEX, 'C/200 index')
    require(sha(checked('protocol.json').read_bytes()) == PROTOCOL, 'protocol')
    idx=json.loads((root/'C200.json').read_text())
    table=list(csv.DictReader(checked(idx['frames']).open()))
    proofs=json.loads(checked(idx['validation']).read_text())
    data=[]
    for cat, a, b in [('face','F0','F3'), ('plate','P0','P2')]:
        base=idx['variants'][a]
        source=checked(base['source'])
        ids=json.loads(checked(base['frame_identity']).read_text())
        require(ids['sha256']==base['source_sha256']==log['inputs'][base['source']], 'source hash')
        truth=json.loads(checked(base['truth']).read_text())
        obs=[json.loads(x) for x in checked(base['observations']).read_text().splitlines()]
        videos=[source]
        runs=[]
        for v in (a,b):
            meta=idx['variants'][v]
            require(all(meta[k]==base[k] for k in ['source','truth','observations','frame_identity']), 'unpaired')
            doc=json.loads(checked(meta['evidence']).read_text())
            frames=[x for x in table if x['variant']==v and x['category']==cat and x['seed']=='200' and x['scenario']=='C']
            require([int(x['frame']) for x in frames]==list(range(180)), 'frame index')
            [proof]=[x for x in proofs if x['variant']==v and x['seed']==200 and x['scenario']=='C']
            videos.append(checked(meta['automatic']))
            replay=proof['replay']
            require(proof['passed'] and replay['passed'] and replay['checked_frame_count']==180 and
                    replay['start_frame']==0 and replay['fps']==30 and proof['output']==meta['automatic'] and
                    replay['output_sha256']==log['inputs'][meta['automatic']] and
                    replay['source_sha256']==meta['source_sha256']==doc['source_sha256'] and
                    replay['plan_sha256']==meta['plan_sha256']==doc['plan_sha256'], 'replay binding')
            require(doc['truth_sha256']==log['inputs'][meta['truth']] and
                    doc['observations_sha256']==log['inputs'][meta['observations']], 'input identity')
            require(doc['longest_frames']==18 and doc['longest_seconds']==.60,'longest interval')
            raw = doc['evidence']['regions']
            by={r['frame']:r for r in raw}
            require(len(by)==len(raw),'only single-target records supported')
            runs.append((v,doc,frames,by))
        rows=[]
        for i in range(180):
            [target]=truth[i]['targets']
            seen=target['observation'] is not None
            require(truth[i]['frame']==obs[i]['frame_index']==i and seen==bool(obs[i]['detections']), 'truth frame')
            require(seen == (not(40<=i<=42 or 100<=i<=117)), 'omitted frames')
            x,y,r,d=target['box']
            row=dict(i=i,category=cat,observed=seen,truth=target['box'],candidate_box=None)
            if seen:
                [inj]=obs[i]['detections']
                require(inj['candidate_id']==target['observation'] and inj['metadata']['synthetic'], 'injection')
                row['score']=inj['score']
            for v,doc,frames,by in runs:
                sample=doc['target_samples'][i]
                frame=frames[i]
                hit,area=sample['hit'],sample['area']
                require(sample['frame']==i and area==(r-x)*(d-y) and seen==int(frame['observed']) and
                        sample['coverage']==hit/area==float(frame['mean_coverage']) and
                        sample['preview']==float(frame['preview_mean_coverage']), 'coverage')
                region=by.get(i)
                candidate=bool(region and region['candidate'])
                kind=region['kind'] if region else 'none'
                require(int(frame['candidate_count'])==candidate and int(frame['strong'])==seen and
                        int(frame['interpolation'])==(kind=='interpolation'), 'evidence kind')
                if seen:
                    require(kind=='strong' and region['candidate_id']==target['observation'] and
                            region['box']==inj['bbox_xyxy'], 'observed provenance')
                elif 40<=i<=42:
                    require((v==a and kind=='none' and hit==0) or
                            (v==b and kind=='interpolation' and not candidate and hit==area), 'short gap')
                else:
                    require(hit==0 and candidate==(v=='F3') and
                            ((candidate and kind=='recovery' and sample['preview']==1) or
                             (not candidate and region is None and sample['preview']==0)), 'long gap')
                if candidate:row['candidate_box']=region['box']
                row[v]=dict(kind=kind,automatic=bool(region and not candidate),hit=hit,area=area,
                            provenance=region['provenance'] if region else None,
                            coverage=hit/area,candidate=candidate)
            row['duration_ms']=timing(i,0<row[b]['coverage']<1)
            rows.append(row)
        data.append((cat,a,b,videos,ids['decoded_bgr_sha256'],rows))
    return data

def backdrop(cat,a,b,rows):
    im=Image.new('RGB',SIZE,WHITE)
    dra=ImageDraw.Draw(im)
    primary=TEAL if cat=='face' else BLUE
    dra.rectangle((0,0,SIZE[0],75),fill=INK)
    text(dra,24,38,cat.upper(),AQUA if cat=='face' else '#9ECBFF',28,'bold')
    text(dra,139,38,'Mixed observation gaps',WHITE,29,'demi')
    text(dra,775,38,'C   /   SEED 200','#CCDBE4',19,'bold','rm')
    dra.line((805,18,805,58),fill='#496478',width=2)
    for x,title,code in zip(X,['Synthetic source','Primary only','Full automatic'],['',a,b]):
        text(dra,x,104,title,INK,24,'bold')
        if code: text(dra,x+384,104,code,primary,23,'bold','rm')
    dra.rectangle((0,405,SIZE[0],459),fill=PALE)
    text(dra,1208,432,'30 fps source   /   20 fps + holds',MUTED,19,'demi','rm')
    text(dra,24,489,'Source frame',MUTED,18,'bold')
    start,unit=292,5
    for left,right in [(40,42),(100,117)]:
        text(dra,start+(left+right+1)*unit/2,488,f'{left}–{right}',INK,19,'bold','mm')
    for i in (0,75,150,179):
        text(dra,start+i*unit+2,488,str(i),MUTED,17,'medium','mm')
    for k,title in enumerate(['Observation','Interpolated','Primary < 100%','Full auto < 100%','Review candidate']):
        y=516+34*k
        text(dra,24,y,title,INK,20)
        dra.rectangle((start,y-6,start+900-1,y+6),fill=LINE)
        for t in rows:
            v=t[a if k==2 else b]
            active=[t['observed'],v['kind']=='interpolation',t[a]['coverage']<1,
                    t[b]['coverage']<1,t['candidate_box'] is not None][k]
            if active:
                col=[primary,'#009987',RED,RED,'#DA811F'][k]
                x=start+t['i']*unit
                dra.rectangle((x,y-6,x+4,y+6),fill=col)
        if k==4 and cat=='plate':
            text(dra,276,y,'None',MUTED,16,'medium','rm')
    return im

def display(base,a,b,row,panels):
    im=base.copy()
    dra=ImageDraw.Draw(im)
    i=row['i']
    observed=row['observed']
    candidate=row['candidate_box']
    primary=TEAL if row['category']=='face' else BLUE
    text(dra,1206,38,f'FRAME  {i:03d} / 179',WHITE,25,'mono','rm')
    for x,panel in zip(X,panels):
        im.paste(panel,(x,TOP))
    if candidate:
        l,t,r,d=candidate
        bounds=(X[0]+round(1.2*l), TOP+round(1.2*t), X[0]+round(1.2*r)-1, TOP+round(1.2*d)-1)
        dra.rectangle(bounds,outline=GOLD,width=3)
        text(dra,X[0]+192,TOP+178,'REVIEW ONLY',GOLD,19,'bold','mm')
    text(dra,24,375,'Observed' if observed else 'No observation',primary if observed else RED,22,'bold')
    text(dra,408,375,('Score %.2f'%row['score']) if observed else ('Candidate box' if candidate else 'Target visible'),
         AMBER if candidate else MUTED,19,'demi','rm')
    for x,v in zip(X[1:],(row[a],row[b])):
        c=v['coverage']
        label='No mask' if c==0 else 'Interpolated' if v['kind']=='interpolation' else 'Partial mask' if c<1 else 'Observed mask'
        color=RED if c<1 else TEAL if label=='Interpolated' else INK
        text(dra,x,375,label,color,21,'demi')
        text(dra,x+384,375,(f'{100*c:.1f}' if 0<c<1 else f'{100*c:.0f}')+'%',color,25,'bold','rm')
    if candidate: note='18-frame gap   /   Amber geometry needs review. No automatic mask.'
    elif 100<=i<=117:note='18-frame gap   /   No automatic mask. Review required.'
    elif 40<=i<=42:note='3-frame gap   /   Interpolation covers the visible target.'
    elif row[b]['coverage']<1:note='Partial coverage   /   An observation can still miss target pixels.'
    elif 43<=i<=55 or 118<=i<=138:note='Observations resume   /   Both masks use observed evidence.'
    else:note='Geometric coverage   /   Longest shortfall 18 frames (0.60 s)'
    text(dra,24,432,note,AMBER if candidate else INK,21,'demi')
    cursor=294+5*i
    dra.rectangle((cursor-2,501,cursor+2,664),fill=WHITE)
    dra.line((cursor,501,cursor,664),fill=INK,width=2)
    dra.polygon([(cursor-6,500),(cursor+6,500),(cursor,508)],fill=INK)
    return im

def palette():
    # Preserve neutral video tones and a compact antialiasing ramp for labels.
    colors=[]
    def add(c):
        if c not in colors: colors.append(c)
    for i in range(0,256,4):add((i,i,i))
    for c in [INK,MUTED,TEAL,BLUE,RED,AMBER,GOLD,AQUA,WHITE,LINE,PALE,'#9ECBFF',
              '#CCDBE4','#009987','#DA811F','#496478']:add(ImageColor.getrgb(c))
    for fg,bg in [(INK,WHITE),(MUTED,WHITE),(RED,WHITE),(TEAL,WHITE),(BLUE,WHITE),
                  (AMBER,WHITE),(INK,PALE),(INK,AQUA),(INK,'#9ECBFF'),(INK,'#CCDBE4'),
                  (GOLD,'#1C1C1C'),(WHITE,INK)]:
        x,y=ImageColor.getrgb(fg),ImageColor.getrgb(bg)
        for j in range(1,14):
            add(tuple(round(l+(r-l)*j/14) for l,r in zip(x,y)))
    require(len(colors)<255,'palette overflow')
    pal=Image.new('P',(1,1))
    pal.putpalette([v for rgb in colors for v in rgb]+[0]*(768-3*len(colors)))
    return pal

def gif_delta(stream,previous,current,delay):
    if previous is None:
        for chunk in GifImagePlugin.getheader(current,info={'loop':0,'optimize':False})[0]:
            stream.write(chunk)
        patch=current
        offset=(0,0)
    else:
        delta=ImageChops.difference(Image.frombytes('L',previous.size,previous.tobytes()),
                                    Image.frombytes('L',current.size,current.tobytes()))
        bbox=delta.getbbox()
        require(bbox is not None,'duplicate frame')
        patch=current.crop(bbox)
        patch.paste(255,mask=delta.crop(bbox).point(lambda x:255 if x==0 else 0))
        offset=bbox[:2]
    for chunk in GifImagePlugin.getdata(patch,offset=offset,duration=delay,disposal=1,transparency=255):
        stream.write(chunk)

def make(root,out,record):
    require(not any(root==x or root in x.parents for x in [out,record]),'keep evidence read-only')
    log=dict(inputs={},versions=dict(python=sys.version.split()[0],cv2=cv2.__version__,
                                    numpy=np.__version__,Pillow=PIL.__version__),
             fonts={n:sha((FONTS/n).read_bytes()) for n in ('Avenir Next.ttc','Menlo.ttc')},
             size=SIZE,source_fps=30,panel_size=PANEL,category_order=['face','plate'],
             duration_rules_ms={'normal':50,'first':450,'last':350,'partial':230,'40-42':700,
                                '100-117':130,'43 and 118':250},verified={})
    clips=load(root,log)
    channels=palette()
    previous=None
    expected=[]
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('wb') as stream:
        for cat,a,b,paths,ids,rows in clips:
            base=backdrop(cat,a,b,rows)
            captures=[cv2.VideoCapture(str(path))for path in paths]
            for cap in captures:
                require(cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==30,'decode')
            try:
                for row in rows:
                    i=row['i']
                    panels=[]
                    for j,cap in enumerate(captures):
                        ok,bgr=cap.read()
                        require(ok and bgr.shape==(180,320,3),'video size')
                        if j==0:require(sha(bgr.tobytes())==ids[i], 'wrong source frame')
                        rgb=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
                        panels.append(rgb.resize(PANEL,Image.Resampling.NEAREST))
                    rgb=display(base,a,b,row,panels)
                    pic=rgb.quantize(palette=channels,dither=Image.Dither.NONE)
                    require(pic.getextrema()[1]<255,'transparency index in use')
                    expected.append((sha(pic.convert('RGB').tobytes()),row['duration_ms']))
                    gif_delta(stream,previous,pic,row['duration_ms'])
                    previous=pic
                require(all(not c.read()[0] for c in captures),'extra source frames')
            finally:
                for c in captures:c.release()
            log['verified'][cat]=dict(frames=len(rows),duration_ms=sum(r['duration_ms'] for r in rows),
                primary=a,full=b,partial=[r['i'] for r in rows if 0<r[b]['coverage']<1],
                interpolated=[r['i'] for r in rows if r[b]['kind']=='interpolation'],
                no_automatic_mask=[r['i']for r in rows if not r[b]['automatic']],
                candidates=[r['i'] for r in rows if r['candidate_box']])
        stream.write(b';')
    with Image.open(out) as animation:
        require(animation.n_frames==len(expected)==360 and animation.size==SIZE,'GIF count or size')
        for slot,(digest,duration) in enumerate(expected):
            animation.seek(slot)
            require(animation.info['duration']==duration and sha(animation.convert('RGB').tobytes())==digest,
                    f'changed GIF timing or pixels at {slot}')
    log.update(output=out.name,bytes=out.stat().st_size,sha256=sha(out.read_bytes()),
               duration_ms=sum(d for _,d in expected),verified_gif_frames=len(expected),
               decoded_rgb_sequence_sha256=sha(''.join(d for d,_ in expected).encode()))
    record.write_text(json.dumps(log,indent=2,sort_keys=True)+'\n')
    print(out.name,log['bytes'],log['duration_ms'],log['verified_gif_frames'])

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--gif',type=Path,required=True)
    cli.add_argument('--record',type=Path,required=True)
    args=cli.parse_args()
    make(args.study.resolve(),args.gif.resolve(),args.record.resolve())
