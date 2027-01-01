# Request for blade photos

We found no set of real-site photos that includes undamaged blades and that we may freely use
(checked 1 January 2027), so the best route is to ask.

| Set | Why not |
|---|---|
| [WTBD](https://doi.org/10.6084/m9.figshare.30210175) | Already used. Nearly every photo shows damage |
| [DTU Nordtank](https://data.mendeley.com/datasets/hd96prn3nc) | Non-commercial licence, and the site refuses automated downloads |
| [Blade30](https://github.com/cong-yang/Blade30) | The best match: 1,302 drone photos of 30 whole blades, on- and offshore. It states no licence, so ask its authors first |
| [CAI-SWTB](https://www.kaggle.com/datasets/mohammadshekaramiz/small-wind-turbine-blade-dataset-cai-swtb) | Six small test blades with damage made on purpose; photos belong to the authors |
| Hugging Face sets | The blade sets we found state no licence |

WTBD's data page says CC BY 4.0, while the [article about it](https://www.nature.com/articles/s41597-026-06762-x)
is CC BY-NC-ND 4.0. We rely on the data page. Confirm with the authors before any commercial use.

## Message to a site owner or inspection company

> Hello,
>
> We are building software that helps inspection drones spot blade damage. To measure how often it
> raises a false alarm, we need photos of blades in normal condition.
>
> Could you share 100 to 200 photos from a past inspection?
>
> - Ordinary inspection photos at full size, from at least 5 turbines
> - Mostly undamaged blades, including dirt, rain marks, bolts and repairs
> - Any existing findings for those photos, if you can share them
>
> Please remove site names, coordinates and serial numbers, or tell us to. We would use the photos
> only to test and improve the detector, would not publish them, and would delete them on request.
> We will send you the results, including what it gets wrong.

Agree in writing: who owns the photos, whether training is allowed as well as testing, whether any
may be published, and when they are deleted.

## Having them labelled

Use [labelling-sheet.csv](labelling-sheet.csv), one row per finding, and one row with `none` for a
clean photo.

1. The expert must not see the detector's answers first.
2. Have a second expert label at least 50 of the same photos. Where they disagree, record both.
3. `severity` is 1 (cosmetic) to 5 (stop the turbine). Use the owner's own scale if they have one,
   and write down which.
4. `x, y, width, height` are fractions of the photo, from its top left corner.
5. Keep all photos of one turbine together: for testing or for training, never both.
