"""Usage: python verify.py path/to/ring-console-map-captures-v1.zip"""
import csv
import hashlib
import io
import math
from pathlib import Path
import re
import struct
import sys
import zipfile

def require(test, message):
    if not test:
        raise ValueError(message)

def verify(path):
    with zipfile.ZipFile(path) as z:
        def table(name):
            return list(csv.DictReader(io.StringIO(z.read(name).decode('utf8'))))

        matches = table('catalogue.csv')
        frames = table('frames.csv')
        rings = table('rings.csv')
        files = {'catalogue.csv', 'frames.csv', 'rings.csv', 'README.md'}
        codes = set()
        digests = set()
        folders = {'ED': 'E-District', 'WE': 'Worlds-Edge', 'SP': 'Storm-Point'}
        require(matches and len(frames) == len(matches)*4 and len(rings) == len(matches)*5, 'counts')
        for m in matches:
            code = m['match_id']
            require(re.fullmatch(r'(ED|SP|WE)-[0-9]{4}', code) and code not in codes, 'match')
            codes.add(code)
            folder = folders[code[:2]] + '/' + code
            require(folder == m['folder'] and m['frames'] == '4', code)
            fs = [r for r in frames if r['match_id'] == code]
            rs = [r for r in rings if r['match_id'] == code]
            require(len(fs) == 4 and len(rs) == 5, code)
            require(int(m['coordinate_rows']) == sum(r['quality'] != 'review' for r in rs), code)
            for i, f in enumerate(fs, 1):
                pair = f'R{i}-R{i+1}'
                file = f'{folder}/{pair}.png'
                files.add(file)
                require(f['path'] == file and f['pair'] == pair, file)
                raw = z.read(file)
                digest = hashlib.sha256(raw).hexdigest()
                require(digest == f['sha256'] and digest not in digests, file)
                digests.add(digest)
                size = struct.unpack_from('>II', raw, 16)
                require(size == (int(f['width']), int(f['height'])), file)
                require(size == (1355-int(f['left_offset']), 1355-int(f['top_offset'])), file)
            for i, r in enumerate(rs, 1):
                require(int(r['ring']) == i and r['source'] == fs[max(0,i-2)]['path'], code)
                coords = [r[k] for k in ('center_x', 'center_y', 'radius')]
                if r['quality'] == 'review':
                    require(coords == ['', '', ''], code)
                else:
                    require(r['quality'] in ('archive', 'rim-fit'), code)
                    require(all(math.isfinite(float(x)) and 0 < float(x) < 1355 for x in coords), code)
        require(len(files) == len(z.namelist()) and set(z.namelist()) == files, 'unexpected files')
        require(z.testzip() is None, 'CRC')
        print(f'OK: {len(codes)} matches, {len(digests)} unique panels, {len(rings)} rings')

if __name__ == '__main__':
    verify(Path(sys.argv[1]))
