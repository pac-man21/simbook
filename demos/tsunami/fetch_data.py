#!/usr/bin/env python3
"""Download the two inputs of the tsunami demo.

  data/bathymetry.asc    ocean depth for the Indian Ocean, cut from NOAA's
                         ETOPO 2022 grid and thinned to 2 arc-minutes. About
                         64 MB of text, so it is not kept in the repository.
  observed_arrivals.csv  places where the arrival of the first wave was timed,
                         from the NOAA NCEI Global Historical Tsunami Database.
                         Small, and already in the repository; fetching it
                         again just refreshes it.

Only the standard library is used. Expect a few minutes for the bathymetry.
"""
import argparse
import csv
import json
import pathlib
import string
import urllib.parse
import urllib.request

# The region the demo solves on, in degrees (east longitude, north latitude).
LON = (20.0, 125.0)
LAT = (-50.0, 30.0)

ERDDAP = "https://oceanwatch.pifsc.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.esriAscii"
HAZEL = "https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1/tsunamis/runups"
EVENT_ID = 2439  # 26 December 2004, off the west coast of Sumatra


def fetch_bathymetry(path, stride):
    # ERDDAP slices are written [(start):stride:(stop)], latitude first.
    query = (f"z[({LAT[0]}):{stride}:({LAT[1]})]"
             f"[({LON[0]}):{stride}:({LON[1]})]")
    url = ERDDAP + "?" + urllib.parse.quote(query, safe="():")
    print(f"bathymetry: every {stride}th point of the 15 arc-second grid ...")
    urllib.request.urlretrieve(url, path)
    print(f"  wrote {path} ({path.stat().st_size / 1e6:.0f} MB)")


def fetch_observations(path):
    rows, page, pages = [], 1, 1
    while page <= pages:
        url = f"{HAZEL}?tsunamiEventId={EVENT_ID}&itemsPerPage=200&page={page}"
        with urllib.request.urlopen(url) as response:
            reply = json.load(response)
        pages = reply["totalPages"]
        rows += reply["items"]
        page += 1

    # Most of the 2000-odd records are surveys of how high the water reached.
    # Keep the ones that also say when it arrived and that fall in our region.
    kept = []
    for r in rows:
        if r.get("travHours") is None or r.get("latitude") is None:
            continue
        if not (LON[0] < r["longitude"] < LON[1] and LAT[0] < r["latitude"] < LAT[1]):
            continue
        # The list above leaves out the free-text comment, which is where the
        # database says if the arrival was hard to pick out of the record.
        with urllib.request.urlopen(f"{HAZEL}/{r['id']}") as response:
            comments = json.load(response).get("comments") or ""
        kept.append({
            "lat": r["latitude"],
            "lon": r["longitude"],
            "travel_minutes": 60 * r["travHours"] + (r.get("travMins") or 0),
            # For tide gauges this is the amplitude: half the largest wave height.
            "amplitude_m": r.get("runupHt") if r.get("runupHt") is not None else "",
            "uncertain": int("uncertain arrival" in comments.lower()),
            "country": string.capwords(r["country"]),
            "name": string.capwords(r["locationName"]),
        })
    kept.sort(key=lambda r: r["travel_minutes"])

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)
    flagged = sum(r["uncertain"] for r in kept)
    print(f"observations: {len(kept)} of {len(rows)} records have an arrival time "
          f"inside the region; {flagged} of those are marked uncertain\n  wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stride", type=int, default=8,
                        help="keep every n-th grid point (8 gives 2 arc-minutes)")
    parser.add_argument("--only", choices=["bathymetry", "observations"])
    args = parser.parse_args()

    data = pathlib.Path(__file__).parent / "data"
    data.mkdir(exist_ok=True)
    if args.only != "observations":
        fetch_bathymetry(data / "bathymetry.asc", args.stride)
    if args.only != "bathymetry":
        fetch_observations(data.parent / "observed_arrivals.csv")


if __name__ == "__main__":
    main()
