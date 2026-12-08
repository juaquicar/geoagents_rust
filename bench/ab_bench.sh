#!/bin/bash
# usage: ab_bench.sh <port> <token> <agent_id>  -> JSON lines
P=$1; T=$2; A=$3; U=http://127.0.0.1:$P
declare -A EP=(
 [tools_list]="/api/tools/"
 [agent_detail]="/api/agents/$A/"
 [gis_features]="/api/gis/features/?layer=demo_points&west=-6.0605&south=37.3205&east=-6.053&north=37.3275&agent_id=$A"
 [mvt_tile]="/api/gis/tiles/$A/demo_lines/14/7916/6358.mvt"
 [mvt_bridge]="/api/gis/mvt/bridge/?agent_id=$A"
)
for name in tools_list agent_detail gis_features mvt_tile mvt_bridge; do
  url="$U${EP[$name]}"
  size=$(/usr/bin/curl -s -o /dev/null -w '%{http_code}:%{size_download}' -H "Authorization: Token $T" "$url")
  for c in 1 64; do
    out=$(/usr/bin/ab -q -k -t 8 -n 10000000 -c $c -H "Authorization: Token $T" "$url" 2>&1)
    rps=$(echo "$out" | awk '/Requests per second/ {print $4}')
    p50=$(echo "$out" | awk '$1=="50%" {print $2}'); p99=$(echo "$out" | awk '$1=="99%" {print $2}')
    mean=$(echo "$out" | awk '/Time per request/ && !/across/ {print $4}')
    fail=$(echo "$out" | awk '/Non-2xx/ {print $3}'); 
    echo "{\"endpoint\":\"$name\",\"c\":$c,\"rps\":$rps,\"mean_ms\":$mean,\"p50_ms\":$p50,\"p99_ms\":$p99,\"non2xx\":${fail:-0},\"probe\":\"$size\"}"
  done
done
