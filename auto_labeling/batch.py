"""Process every selected MCAP and create one globally indexed review collection."""
from argparse import Namespace
import json
import os
from pathlib import Path
import re
import shutil
from .__main__ import process,write_json


def natural_key(path):
    return [int(s) if s.isdigit() else s for s in re.split(r'(\d+)',path.name)]


def combine_segment(segment, destination, manifest, source_index):
    source_manifest=json.loads((segment/'manifest.json').read_text())
    for frame in source_manifest['frames']:
        old=frame['frame'];new=f'{len(manifest["frames"]):06d}'
        if len(new)!=6:
            raise ValueError('Collection exceeds six-digit KITTI frame ID capacity')
        record=json.loads((segment/'proposals'/f'{old}.json').read_text())
        record.update(frame=new,segment_frame=old,source_mcap=source_manifest['source'],source_segment=source_index)
        for box in record['objects']:
            if box.get('track_id') is not None:
                box['track_id']=f'{source_index}:{box["track_id"]}'
        write_json(destination/'proposals'/f'{new}.json',record)
        src=segment/'points'/f'{old}.npz';dst=destination/'points'/f'{new}.npz'
        try:os.link(src,dst)
        except OSError:shutil.copy2(src,dst)
        entry=dict(frame,frame=new,segment_frame=old,source_mcap=source_manifest['source'],source_segment=source_index)
        manifest['frames'].append(entry)


def process_directory(args):
    from .lazy import excluded
    sources=sorted((p for p in args.directory.glob('*.mcap') if not excluded(p)),key=natural_key)
    if args.exclude_filtered:
        sources=[p for p in sources if 'filtered' not in p.stem.lower()]
    if not sources:
        raise ValueError('No matching MCAP files')
    if args.output.exists():
        raise FileExistsError('Choose a new batch output directory; existing reviews are preserved')
    args.output.mkdir(parents=True)
    for sub in ['points','proposals','reviews','segments']:(args.output/sub).mkdir()
    cfg=json.loads(args.config.read_text())
    manifest=dict(version=1,state='processing',source=str(args.directory.resolve()),config=cfg,frames=[],sources=[],
                  conventions={'coordinates':'processing frame, meters, right handed, +Z up','center':'geometric center',
                               'dimensions':'length,width,height','yaw':'radians counterclockwise about +Z'},
                  overlap_warning='Filtered copies and split files may overlap or be temporally adjacent. Keep one recording in one training/evaluation partition.')
    write_json(args.output/'manifest.json',manifest)
    try:
        for i,source in enumerate(sources):
            segment=args.output/'segments'/f'{i:03d}_{source.stem}'
            print(f'File {i+1}/{len(sources)}: {source.name}',flush=True)
            process(Namespace(mcap=source,topic=args.topic,config=args.config,output=segment,start=0,stride=args.stride,limit=args.limit_per_file))
            combine_segment(segment,args.output,manifest,i)
            manifest['sources'].append(dict(path=str(source.resolve()),segment=i,possible_filtered_duplicate='filtered' in source.stem.lower()))
            write_json(args.output/'manifest.json',manifest)
        manifest['state']='complete'
    except Exception as error:
        manifest['state']='failed';manifest['error']=str(error)
        raise
    finally:
        write_json(args.output/'manifest.json',manifest)
    print(f'Collection ready: {len(sources)} MCAPs, {len(manifest["frames"])} frames in {args.output}',flush=True)
