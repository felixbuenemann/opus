#!/usr/bin/env python3
"""Stores the quantized layers of DNN data files with two 4-bit weights per byte.

usage: pack_int4_weights.py [-n] [-o DIR] dnn/plc_data.c dnn/fargan_data.c ...

A layer is repacked when every one of its weights is in [-8, 7], which is what a model that was
trained or fine-tuned for 4-bit weights looks like once exported. Nothing is rounded, so the
model stays the same. (On x86 the output can still differ in the last bits, the way it does
between the SSE and AVX2 kernels, because 4-bit layers take signed inputs there.) Layers with
larger weights and sparse layers stay as they are; a file can mix both kinds, because
linear_init() looks at the type of each array.

The SU bias of a repacked layer is dropped, since the 4-bit kernels don't use it.

The files are rewritten in place unless -o is given. -n only reports what would be done.
"""

import argparse
import os
import re
import sys

# One array as wexchange writes it, also after scripts/shrink_model.sh.
ARRAY = re.compile(
    r'#define WEIGHTS_(?P<name>\w+)_DEFINED\n'
    r'#define WEIGHTS_(?P=name)_TYPE WEIGHT_TYPE_(?P<type>\w+)\n'
    r'(?P<static>static )?const (?P<ctype>\w+) (?P=name)\[(?P<size>\d+)\] = \{(?P<body>[^}]*)\};')

SUFFIX = '_weights_int8'


def pack(values):
    """32 weights are a block of 8 rows by 4 columns, row after row. A byte takes one weight from
    the first four rows in its low nibble, with 8 added, and the one 4 rows below it in its high
    nibble, in two's complement (see cgemv8x4_int4() in dnn/vec.h)."""
    out = []
    for block in range(0, len(values), 32):
        for k in range(16):
            out.append((values[block + k] + 8) | ((values[block + 16 + k] & 0xF) << 4))
    return out


def subias_block(text, name):
    """The array with its USE_WEIGHTS_FILE guard, or just the array if the guard isn't there."""
    array = r'#define WEIGHTS_%s_DEFINED\n.*?\};\n' % re.escape(name)
    guarded = re.search(r'#ifndef USE_WEIGHTS_FILE\s*' + array + r'\s*#endif /\* USE_WEIGHTS_FILE \*/\n',
                        text, re.S)
    return guarded or re.search(array, text, re.S)


def convert(text, report):
    names = {m.group('name') for m in ARRAY.finditer(text)}
    saved = 0
    drop = []

    def repack(m):
        nonlocal saved
        name = m.group('name')
        if not name.endswith(SUFFIX) or m.group('type') != 'int8':
            return m.group(0)
        layer = name[:-len(SUFFIX)]
        values = [int(v) for v in re.findall(r'-?\d+', m.group('body'))]
        if len(values) != int(m.group('size')):
            sys.exit('%s: expected %s values, found %d' % (name, m.group('size'), len(values)))
        if layer + '_weights_idx' in names:
            report('  %-32s %7d weights  left alone, sparse' % (layer, len(values)))
            return m.group(0)
        if min(values) < -8 or max(values) > 7 or len(values) % 32:
            report('  %-32s %7d weights  left alone, range [%d, %d]' % (layer, len(values), min(values), max(values)))
            return m.group(0)
        packed = pack(values)
        saved += len(values) - len(packed)
        if layer + '_subias' in names:
            drop.append(layer + '_subias')
        report('  %-32s %7d weights  packed' % (layer, len(values)))
        lines = [', '.join(str(v) for v in packed[i:i + 16]) for i in range(0, len(packed), 16)]
        return ('#define WEIGHTS_%s_DEFINED\n#define WEIGHTS_%s_TYPE WEIGHT_TYPE_int4\n%sconst opus_uint8 %s[%d] = {\n    %s\n};'
                % (name, name, m.group('static') or '', name, len(packed), ',\n    '.join(lines)))

    text = ARRAY.sub(repack, text)
    for name in drop:
        m = subias_block(text, name)
        size = ARRAY.search(m.group(0))
        saved += 4 * int(size.group('size'))
        text = text[:m.start()] + text[m.end():]
    return text, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('files', nargs='+', help='generated *_data.c files')
    parser.add_argument('-o', '--output-dir', help='write the result here and keep the input files as they are')
    parser.add_argument('-n', '--dry-run', action='store_true', help='report only')
    args = parser.parse_args()
    total = 0
    for path in args.files:
        with open(path) as f:
            text = f.read()
        print(path)
        text, saved = convert(text, print)
        print('  %d bytes less' % saved)
        total += saved
        if args.dry_run:
            continue
        out = os.path.join(args.output_dir, os.path.basename(path)) if args.output_dir else path
        with open(out, 'w') as f:
            f.write(text)
    print('total: %d bytes less' % total)


if __name__ == '__main__':
    main()
