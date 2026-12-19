#!/bin/bash
set -eu
dir=$(dirname "$0")
measure() {
    label=$1
    shift
    /usr/bin/time -f '%e %M %U %S' -o "$label.time" timeout 10h "$@"
}
for n in "$@"; do
    measure export$n python "$dir/export.py" "$n"
    measure beagle$n java -XX:ActiveProcessorCount=1 -Xmx8g -jar beagle.jar \
        gt=gt$n.vcf ref=ref$n.vcf map=chr.map out=beagle$n nthreads=1
    measure phased_beagle$n java -XX:ActiveProcessorCount=1 -Xmx8g -jar beagle.jar \
        gt=ph$n.vcf ref=ref$n.vcf map=chr.map out=phased_beagle$n nthreads=1 ap=true
done
