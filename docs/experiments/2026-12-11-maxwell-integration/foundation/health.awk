# GNU awk. Compare launch-to-health seconds, with a positive ratio for a slowdown.
function median(a,    sorted,n) {
    n=asort(a,sorted,"@val_num_asc")
    return (sorted[int((n+1)/2)]+sorted[int((n+2)/2)])/2
}
function variation(a,    m,i,d) {
    m=median(a)
    for(i in a) d[i]=(a[i]<m?m-a[i]:a[i]-m)
    return median(d)/m
}
$1 ~ /^pair-warm-[01]$/ {warm++;next}
{
    i=int((NR-3)/2)
    arm=((NR-3)%2+i)%2
    if($1!="pair-"i"-"arm || $2<=0) bad=1
    if(arm==0) base[i]=$2/1e9
    else candidate[i]=$2/1e9
}
END {
    if(bad || warm!=2 || length(base)!=5 || length(candidate)!=5)exit 1
    srand(0)
    for(j=1;j<=10000;j++){
        for(i=1;i<=5;i++){
            k=int(5*rand())
            x[i]=base[k]; y[i]=candidate[k]
        }
        ratios[j]=median(y)/median(x)-1
    }
    asort(ratios,ordered,"@val_num_asc")
    print "base_s",median(base),"candidate_s",median(candidate)
    print "MAD/median",variation(base),variation(candidate)
    print "slowdown",median(candidate)/median(base)-1,"95% bounds",ordered[250],ordered[9750]
}
