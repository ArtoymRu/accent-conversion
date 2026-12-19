#!/usr/bin/env bash
set -euo pipefail
# Same archive join and forced alignment as 3f0e4e3 with Hindi and its single relevant shard.
sed -e "s/^LANGS=.*/LANGS=('hindi',)/" -e 's/get,\[1,2,5,6\]/get,[3]/' ../selective-accentflow/archive.py > private/hindi_archive.py
sed "s/for lang in \['English','Russian','French','Spanish'\]/for lang in ['Hindi']/" ../selective-accentflow/force.py > private/hindi_align.py
python private/hindi_archive.py
python private/hindi_align.py
