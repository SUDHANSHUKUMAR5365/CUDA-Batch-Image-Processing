"""Check actual batch evidence and export a dependency-free PNG preview."""
import csv
import struct
import zlib
from pathlib import Path

with open('results/performance.csv', newline='') as f:
    rows = list(csv.DictReader(f))
assert len(rows) >= 200 and len({r['image'] for r in rows}) == len(rows)
for r in rows:
    assert r['verified'] == 'true'
    for stage in ('grayscale', 'blurred', 'edges'):
        assert (Path('output') / stage / Path(r['image']).with_suffix('.pgm')).stat().st_size > int(r['width'])*int(r['height'])
assert 'SUCCESS' in Path('results/execution_log.txt').read_text()
def read(path, channels):
    with open(path,'rb') as f:
        assert f.readline().strip() == (b'P6' if channels==3 else b'P5')
        w,h=map(int,f.readline().split()); assert f.readline().strip()==b'255'
        data=f.read(); assert len(data)==w*h*channels
    return w,h,data
name=rows[0]['image']; w,h,rgb=read(Path('input')/name,3)
images=[rgb]
for stage in ('grayscale','blurred','edges'):
    _,_,gray=read(Path('output')/stage/Path(name).with_suffix('.pgm'),1)
    images.append(bytes(v for pixel in gray for v in (pixel,pixel,pixel)))
raw=b''.join(b'\x00'+b''.join(im[y*w*3:(y+1)*w*3] for im in images) for y in range(h))
def chunk(tag,data):
    return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xffffffff)
Path('results/preview.png').write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w*4,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))
print(f'PASS: {len(rows)} distinct images verified; preview saved to results/preview.png')
