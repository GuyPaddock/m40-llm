def median: sort | length as $n | (.[($n-1)/2|floor]+.[$n/2|floor])/2;
def describe:
    median as $m |
    {median:$m,mad_fraction:(map((.-$m)|fabs)|median / $m),min:min,max:max};
map(select(has("op"))) | group_by(.op) | map(
    sort_by(.trial,.arm) as $rows |
    select(($rows|length)>0) | .[0].op as $name |
    ($rows | map(select(.trial>=0))) as $trials |
    ($trials|length/2) as $n |
    if (($n==5 or $n==10) and
        ($rows|map([.trial,.arm]))==[range(-2;$n) as $i | [$i,0],[$i,1]] and
        all($rows[]; .calls==(if .trial<0 then 1 else 32 end) and
            .event_us>0 and .wall_us>0 and .submit_us>0 and
            .bits==(if .op=="Head" then 151936 else 2048 end)))
    then {op:$name,pairs:$n,arms:($trials|group_by(.arm)|map({
            arm:.[0].arm,event_us:(map(.event_us)|describe),
            wall_us:(map(.wall_us)|describe),submit_us:(map(.submit_us)|describe)}))}
    else error("invalid operator trials") end
)
