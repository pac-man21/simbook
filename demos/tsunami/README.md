# Tsunami arrival times, 26 December 2004

How long did the Indian Ocean tsunami take to reach each coast? This demo
computes that from a map of ocean depth and compares it with what tide gauges
recorded.

![Computed arrival time across the Indian Ocean](../../docs/figures/tsunami_map.png)

## The idea

A tsunami's wavelength is hundreds of kilometres, far more than the ocean is
deep. Waves like that travel at a speed set by the depth $h$ alone:

$$c = \sqrt{g\,h}.$$

In 4000 m of water that is about 200 m/s, or 700 km/h. On a 50 m continental
shelf it is 22 m/s.

So a depth map is a speed map, and the time the front first reaches each point
solves the Eikonal equation $|\nabla T| = 1/c$. That is what
[fast marching](../../docs/methods.md#3-fast-marching-for-the-eikonal-equation)
computes. Land is given speed zero, which the solver treats as a wall.

The grid is in latitude and longitude, so cells get narrower away from the
equator. The solver takes a separate cell width for every row to handle that.

## Running it

```sh
python3 demos/tsunami/fetch_data.py          # downloads about 64 MB, once
./build/tsunami demos/tsunami/data/bathymetry.asc \
                demos/tsunami/observed_arrivals.csv results/tsunami
.venv/bin/python demos/tsunami/plot.py results/tsunami docs/figures
```

The grid has 7.6 million cells (2 arc-minutes, roughly 3.7 km). The program
solves on it three times, once per source described below, and takes under
five seconds in all on a laptop.

Two optional arguments follow the output directory: `COARSEN` keeps every
k-th grid point, and `ORDER` picks the first- or second-order scheme (default
2). They are how the resolution table further down was made.

## Data

- **Depth:** NOAA's ETOPO 2022 global relief model, taken at every 8th point
  of the 15 arc-second grid, for 20°E to 125°E and 50°S to 30°N.
- **Observed arrivals:** the NOAA NCEI/WDS Global Historical Tsunami Database,
  event 2439. It holds 2177 records for this tsunami. Most are surveys of how
  high the water reached; 59 inside the region also give the travel time of
  the first wave, all from tide gauges. Those 59 are in
  [`observed_arrivals.csv`](observed_arrivals.csv), with the wave amplitude at
  each and a flag for the ones the database itself marks as an "uncertain
  arrival". Only one is flagged: Broome, in north-west Australia.

## Where the wave starts

The earthquake did not happen at a point. The fault broke northwards from the
epicentre off Sumatra for 1200 to 1300 km, past the Nicobar and Andaman
Islands, over about eight to ten minutes (Lay et al. 2005; Ammon et al. 2005).
The demo is run from three sources:

- **Point:** the epicentre alone.
- **Fault, instant:** the sea floor over the whole fault, all starting at
  $t = 0$.
- **Fault, timed:** the same area, with each part starting when the model
  below says it moved.

The fault is the five-segment source of Grilli et al. (2007), with the numbers
as tabulated by Ioualalen et al. (2007, Table 1). Each segment is a rectangle
given by the position of its centre, its compass direction, its length and
width, and a time. They are drawn on the map above.

| Segment | Centre | Strike | Length | Width | Starts at |
|---|---|---|---|---|---|
| 1 | 94.57°E, 3.83°N | 323° | 220 km | 130 km | 0 s |
| 2 | 93.90°E, 5.22°N | 348° | 150 km | 130 km | 212 s |
| 3 | 93.21°E, 7.41°N | 338° | 390 km | 120 km | 528 s |
| 4 | 92.60°E, 9.70°N | 356° | 150 km | 95 km | 853 s |
| 5 | 92.87°E, 11.70°N | 10° | 350 km | 95 km | 1213 s |

The start times are the paper's trigger times less its 60-second rise time.
They spread the motion over twenty minutes, which is slower than the eight to
ten minutes of the earthquake rupture itself; the authors chose them to fit
tsunami records. An earlier version of this demo used a line placed by eye
along the plate boundary. On the same 58 gauges and with the same first-order
scheme, replacing it with the published segments took the mean error from
+13.8 to +0.9 minutes and the RMS from 24.0 to 21.4.

## Result

![Predicted against observed arrival at the tide gauges](../../docs/figures/tsunami_gauges.png)

Predicted minus observed arrival over the 58 gauges not flagged as uncertain,
in minutes:

| Source | Mean | RMS | Median absolute error |
|---|---|---|---|
| Point | +32.1 | 48.5 | 28.1 |
| Fault, instant | −4.6 | 21.5 | 13.9 |
| Fault, timed | −1.2 | 23.5 | 13.9 |

Travel times in the data run from 15 minutes to 13 hours, so a median error of
14 minutes is a few percent for most gauges.

Going from the point to the fault removes a half-hour bias. The gauges that
gain most are the ones north of the epicentre, around the Bay of Bengal. From
a point source the wave has to travel north first; in reality the sea floor
moved right next to them.

Adding the timing changes little over the whole set: the mean moves 3 minutes
closer to zero and the scatter is slightly larger. It matters close to the
fault. Port Blair in the Andaman Islands sits on top of segment 5 and recorded
the wave after 15 minutes. The instant source says 0, the timed source says
20.

### Does the grid resolution matter?

The timed source on coarser versions of the grid, with both schemes:

| Cell size | First order: mean / RMS | Second order: mean / RMS |
|---|---|---|
| 16 arc-minutes | +23.8 / 39.4 | +4.9 / 26.8 |
| 8 arc-minutes | +11.6 / 27.3 | −0.4 / 23.4 |
| 4 arc-minutes | +5.5 / 25.4 | −2.6 / 24.3 |
| 2 arc-minutes | +4.2 / 24.1 | −1.2 / 23.5 |

The first-order scheme predicts late on coarse grids and creeps towards the
second-order answer as the grid is refined. The second-order scheme is already
within a few minutes of its final value at 8 arc-minutes. So at 2 arc-minutes
the numerical error is a few minutes at most, and an RMS of 23 minutes is
mostly not a numerical error. It comes from the model and the data.

Note that the first-order run at 2 arc-minutes has the smaller
median error, 10.2 minutes against 13.9. That is two errors cancelling. The
first-order scheme runs a few minutes late, and the model without it runs a
few minutes early.

### What the model leaves out

- **Gauges are in harbours.** The nearest ocean cell can be several kilometres
  from the instrument, across shallow water where the wave is slow. That
  makes real arrivals later than the model in some places and is invisible at
  this resolution.
- **Only the first arrival is modelled.** There is no wave height here, no
  reflection and no flooding. Those need the shallow-water equations.
- **Long-wave speed everywhere.** $c = \sqrt{gh}$ ignores dispersion and the
  Earth's rotation. Both are small corrections for a first-arrival estimate.
- **The source is a set of rectangles** that start moving all at once along
  their length. The real slip varied along the fault.

### The misfits

- **The far side of the Andaman Sea** (Belawan in Sumatra; Ranong, Tarutao and
  Kuraburi in Thailand): predicted 37 to 56 minutes late. These lie across
  shallow water from the source, where a small error in the depth of the
  shelf, or in where the source ends, changes the travel time a lot. Trang, on
  the same coast, is 40 minutes early.
- **St. Martin's Island, Bangladesh:** predicted 74 minutes late, the largest
  miss among the 58. It is in the far north-east of the Bay of Bengal. No
  explanation is offered; the amplitude recorded there, 0.31 m, does not
  suggest a signal too weak to time.
- **Perth (Barrack):** predicted 65 minutes early. The gauge's coordinates
  put it in the city, about 15 km up the Swan River from the sea. The grid has
  no river, so the model gives the time at the coast. Fremantle, at the river
  mouth, is predicted 13 minutes early.
- **Broome, Australia:** observed 10 h 05 min, predicted 7 h 00 min. This one
  is left out of the statistics, because the database marks its arrival as
  uncertain and gives the wave's amplitude there as 4 cm, against 30 to 52 cm
  at the other gauges on that coast. Those others (Port Hedland, Cape Lambert,
  King Bay, Onslow) fit to within about 20 minutes. The likeliest reading is that
  the first small wave at Broome was not picked out of the record; Merrifield
  et al. (2005) remark that stations on the Australian north-west shelf
  "showed little indication of the tsunami". That is an inference from the
  database, not something checked against the tide-gauge trace.

NOAA publishes travel-time maps for this event computed the same way, as first
arrivals from the long-wave speed, and says of them that computed times are
usually within about an hour of the observed ones. This demo is in that range.

## References

- C. J. Ammon et al., "Rupture process of the 2004 Sumatra-Andaman
  earthquake", *Science* 308, 1133 (2005).
- S. T. Grilli, M. Ioualalen, J. Asavanant, F. Shi, J. T. Kirby and P. Watts,
  "Source constraints and model simulation of the December 26, 2004 Indian
  Ocean tsunami", *J. Waterway, Port, Coastal, Ocean Eng.* 133, 414 (2007).
- M. Ioualalen, J. Asavanant, N. Kaewbanjak, S. T. Grilli, J. T. Kirby and
  P. Watts, "Modeling the 26 December 2004 Indian Ocean tsunami: case study of
  impact in Thailand", *J. Geophys. Res.* 112, C07024 (2007). The segment
  table used here.
- T. Lay et al., "The great Sumatra-Andaman earthquake of 26 December 2004",
  *Science* 308, 1127 (2005).
- M. A. Merrifield et al., "Tide gauge observations of the Indian Ocean
  tsunami, December 26, 2004", *Geophys. Res. Lett.* 32, L09603 (2005).
- A. B. Rabinovich, R. N. Candella and R. E. Thomson, "Energy decay of the
  2004 Sumatra tsunami in the world ocean", *Pure Appl. Geophys.* 168, 1919
  (2011). The source of the NOAA arrival times for the Australian gauges.
