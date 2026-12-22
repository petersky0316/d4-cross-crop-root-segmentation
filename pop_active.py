#!/usr/bin/env python3
"""Pop the first *active* queue row, leaving parked rows in place.

The worker loop used to do `head -n1` plus an unconditional `tail -n +2`, so whichever line sat at
the head was deleted even when it was a `# PARKED(...)` marker; the shell then evaluated that comment
as a no-op job and the park decision — with its reason — vanished from the queue.  This reader
keeps comment and blank lines untouched and removes only the first row a worker may actually run.

Usage: python pop_active.py <queue-file>   (prints the popped row, or nothing when none is active)
"""
import os
import sys


def is_active(line):
    return bool(line.strip()) and not line.startswith('#')


def main():
    q = sys.argv[1]
    lines = open(q, encoding='utf-8').read().splitlines()
    popped = next((l for l in lines if is_active(l)), None)
    if popped is None:
        return
    keep = [l for l in lines if l is not popped]
    tmp = q + '.pop'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write('\n'.join(keep) + ('\n' if keep else ''))
    os.replace(tmp, q)
    print(popped)


if __name__ == '__main__':
    main()
