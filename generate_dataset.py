"""Generate reproducible synthetic RGB test images, no external dependencies."""
import argparse
from pathlib import Path
import random

p = argparse.ArgumentParser()
p.add_argument('--count', type=int, default=200)
p.add_argument('--size', type=int, default=256)
p.add_argument('--output', default='input')
a = p.parse_args()
if a.count < 1 or not 16 <= a.size <= 2048:
    p.error('count must be positive and size must be 16–2048')
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
for index in range(a.count):
    rng = random.Random(index + 2026)
    w = h = a.size
    cx, cy = rng.randrange(w), rng.randrange(h)
    radius = rng.randrange(max(2,w//10), max(3,w//3))
    data = bytearray()
    for y in range(h):
        for x in range(w):
            inside = (x-cx)**2 + (y-cy)**2 < radius**2
            stripe = ((x//max(1,w//8) + y//max(1,h//8)) % 2)*40
            noise = rng.randrange(20)
            data.extend(((x*255//w+stripe+noise)%256, (y*255//h+index*7+noise)%256, (220 if inside else 35)+noise))
    (out / f'image_{index:04d}.ppm').write_bytes(f'P6\n{w} {h}\n255\n'.encode()+data)
print(f'Generated {a.count} synthetic RGB images in {out}')
