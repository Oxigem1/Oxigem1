# Syzygy test tables

Small real Syzygy endgame tables (3 pieces) for the tests in
`src/syzygy/mod.rs`: `KPvK`, `KQvK`, `KRvK`, `KBvK`, `KNvK` (WDL, `.rtbw`)
and `KPvK.rtbz` (DTZ). Unchanged copies of the files from the 3-4-5 set
(mirror https://tablebase.lichess.ovh/tables/standard/3-4-5/), generated
with Ronald de Man's Syzygy generator. The full set (about 1 GB) is not in
git; by default `engine tbprobe` and `engine tbcheck` look for it in a
folder `syzygy` next to `engine/`.
