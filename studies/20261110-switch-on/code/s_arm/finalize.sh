#!/usr/bin/env bash
# finalize.sh   Inventory of the staging shaping snapshot, rename to source_v2shape_<first 12 hex of the inventory sha256>,
# then read-only like the other snapshots (directories r-x, files r-- for the owner; ACL entries untouched). No removal.
set -euo pipefail
cd /l/users/yelarys.yertaiuly/cws-runs/_src
ST=staging_v2shape_20261110; T=/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/switch_dryrun/tools/shape_build
[ -d "$ST" ] && [ ! -e "$ST.SHA256SUMS" ]
python3 -I $T/inventory2.py "$ST" "$ST.SHA256SUMS"
H=$(sha256sum "$ST.SHA256SUMS" | cut -c1-12); NEW=source_v2shape_$H
[ ! -e "$NEW" ] && [ ! -e "$NEW.SHA256SUMS" ]
mv "$ST" "$NEW"; mv "$ST.SHA256SUMS" "$NEW.SHA256SUMS"
python3 -I $T/inventory2.py "$NEW"        # must say identical
chmod -R u-w "$NEW"; chmod u-w "$NEW.SHA256SUMS"
ls -ld "$NEW" "$NEW.SHA256SUMS"; getfacl -p "$NEW" | head -n 11
echo "SNAPSHOT $NEW files $(wc -l < $NEW.SHA256SUMS) inventory $(sha256sum $NEW.SHA256SUMS | cut -c1-64)"
