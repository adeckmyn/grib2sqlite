# grib2sqlite

Interpolate grib files to sqlite tables for the harp verification tool.
Can be called via command line or used as a module.

## Command line

    python3 -m grib2sqlite <options> <grib file(s)>

usage: grib2sqlite [-h] [-p param_file] [-s station_file] [-m model_name]
                   [-t output_template] [-o output_path] [-d debug_level]
                   [-e] [--det-member N] [-c clim_file]
                   [--macro NAME=VALUE] [--params NAME[,NAME...]] [--cleanup]
                   /path/to/file(s) [/path/to/file(s) ...]

### positional arguments:

    /path/to/file(s)
    Wild cards are allowed.

### options:

*  -h, --help          show help message and exit
*  -p <param_file>       parameter list file (json)
*  -s <station_file>     station list file (csv)
*  -m <model_name>       base model name used in SQLite (deterministic fields get a _det suffix, ensemble members get _mbrNNN)
*  -t <output_template>  template used for SQLite files
*  -o <output_path>      path used for SQLite files
*  -d <debug_level>      verbosity level (0...3) default: 1
*  -e, --ensemble        treat input as ensemble data (members in _mbrNNN columns)
*  --det-member <N>      with -e, member number used for records without a perturbationNumber (default: 0, i.e. _mbr000)
*  -c, --clim <clim_file>  GRIB file with the model orography, written as `model_elevation` for T2m, and the land/sea mask if a parameter needs it (see below)
*  --macro <NAME=VALUE>  set a macro of the parameter list, overriding the file (see [Macros](#macros)). Can be given several times.
*  --params <NAME[,NAME...]>  only extract these parameters (harp_param names) from the parameter list (see [Selecting parameters](#selecting-parameters)). Can be given several times.
*  --cleanup            delete existing rows for the written keys before upserting (default: merge/upsert only)

Option `-d0` surpresses all messages except errors, `-d1` adds warnings, and so on up to `-d3` that will output a large amount of debugging information.

### Exit status

All input file names/patterns are checked before anything is processed. A GRIB file that can not be processed (e.g. no stations inside the domain, clim file on a different grid, unreadable file) is reported with a one-line error and the next file is processed. A summary is given at the end.

* **0**: all files processed
* **1**: at least one file could not be processed (or an unexpected error occurred)
* **2**: usage error: invalid arguments, a file name/pattern that matches no file, an unreadable or invalid parameter or station list, or a problem with the clim file (no orography, or no land/sea mask while a parameter needs one). Nothing is processed.

When used as a module, `parse_grib_file()` raises `grib2sqlite.Grib2SqliteError` for such problems.

Note for module users: `read_model_elevation()` now returns the model elevation as a dict with one array per weight set (`bilin`, `nearest`, and with a land/sea mask also `bilin_lsm`, `nearest_lsm`), instead of a single (bilinear) array.

## Ensemble mode

With `-e`, records that have a `perturbationNumber` are written to `<model>_mbrNNN` columns. Records without one (deterministic fields) are written to member 0 by default. Use `--det-member <N>` to choose another member number, e.g. when each member forecast is supplied as a separate deterministic GRIB file:

    python3 -m grib2sqlite -e --det-member 7 -m IFSENS member007.grib2
    python3 -m grib2sqlite -e --det-member 8 -m IFSENS member008.grib2

Both runs must use the same model name, output template/path and parameter list. Rows are merged by upsert, so the second run adds its member column without erasing the first. Do **not** combine this with `--cleanup`: it deletes the whole row for a key before writing, which would remove member columns written by earlier runs.

Note that the productDefinitionTemplateNumber and typeOfStatisticalProcessing keys of ensemble data differ from deterministic data, so an ensemble-specific parameter list is usually needed.

## Station list

The station list shoud be given as a .csv file. As an example, there is a default list in the data sub-directory containing a global set of SYNOP stations.

The .csv should have (at least) the following columns:

* **SID**: Station ID (e.g. WMO code)
* **lat**, **lon**: latitude and longitude
* **elev**: elevation above sea level (optional). Written to the `elev` column for T2m parameters; NULL if the column is absent.
* **name**
* **lsm**: land/sea type of the station (optional): `1` for land, `0` for sea. An empty value, or no `lsm` column at all, means land. Only used by parameters with `"lsm": true` (see [Land/sea mask](#landsea-mask)). Any other value is an error.

## Model elevation

For T2m parameters (any parameter name containing `T2m`), the SQLite tables also get the columns `elev` (station elevation, from the station list) and `model_elevation` (model orography interpolated to the station). Unknown values are written as NULL.

The model orography is read from a separate GRIB file given with `-c`/`--clim`, typically a climate file:

    python3 -m grib2sqlite -c clim.grib2 -m MYMODEL fc*.grib2

The first record with shortName `z`, `orog`, `h` or `gh` at `typeOfLevel=surface` is used; geopotential (m2 s-2) is converted to metres. The file must be on the same grid as the forecast data: this is checked (including the projection), and the run stops if the grids differ. A forecast file that itself contains the surface orography can also be passed as its own clim file. No height correction is applied to T2m.

The orography is interpolated in the same way as the T2m parameter it is written with: same **method**, and same **lsm** setting. So T2m with `"method":"nearest"` gets the orography of the nearest grid point (previously it was always bilinear), and T2m with `"lsm":true` gets the orography of the grid points of the station's own land/sea type. MAXT2m, MINT2m etc. each follow their own settings.

## Land/sea mask

Near the coast, bilinear interpolation mixes land and sea grid points. For T2m in particular that is often not wanted. A parameter can therefore ask for interpolation that only uses grid points of the same type (land or sea) as the station, with `"lsm": true` in the parameter list (see below). Without it (the default), nothing changes.

* The mask is read from the clim file (`-c`): the first record with shortName `lsm` at the surface (GRIB-1 table 128 parameter 172, GRIB-2 2/0/0), or GRIB-2 discipline 2, category 0, number 0 at the surface or at 0 m above ground. It must be on the same grid as the orography. A grid point is land if the mask value is at least 0.5; missing values are neither land nor sea.
* The station type comes from the `lsm` column of the station list; by default every station is land.
* **bilin** with `lsm`: the neighbours of the other type get weight 0, and the weights of the others are rescaled to sum to 1. **nearest** with `lsm`: the nearest point if it has the right type, otherwise the nearest of the 4 surrounding points that has.
* A station without any surrounding grid point of its own type keeps the normal interpolation. The number of such stations is logged (`-d2`), and their SIDs at `-d3`.
* If a parameter has `"lsm": true` and there is no clim file, or the clim file has no mask, the run stops with an error before anything is processed. If no parameter needs the mask and the clim file has none, a warning is given and the run continues.

The SQLite tables do not record how a value was interpolated. Re-running with `lsm` overwrites the earlier values in the same columns. To compare both, use a different model name (e.g. `-m MYMODEL_lsm`).

## Parameter list

The parameters are prescribed in a .json file. There is a default file that shows the main structures available. The json file contains either a (single) list of parameter descriptors explained below, or an object with that list as `"parameters"` and a set of `"macros"` (see [Macros](#macros)).

```
"SID","lat","lon","elev","name"
1001,70.9331,-8.6667,9.4,"JAN MAYEN"
1002,80.0592,16.25,8,"VERLEGENHUKEN"
```

### Selecting parameters

With `--params T2m,S10m` (or `harp_params=["T2m", "S10m"]` in `parse_grib_file`) only the given parameters are extracted; the rest of the list is ignored. Names are exact (case-sensitive) `harp_param` values, and all entries with a selected name are kept. A name that is not in the parameter list is an error, and nothing is processed. The selection is made before the list is checked, so an unselected parameter with `"lsm": true` does not require a clim file, and an error in an unselected entry is not reported. A combined parameter (e.g. S10m) does not need its components to be selected.

### Simple parameters

Basic variables that can be read from a single GRIB record, can be described by a dict with the following three elements

* **harp_param**: the "harp" name for the variable
* **method**: interpolation method (bilin or nearest). Default: bilin.
* **lsm**: (optional) `true` to use only grid points of the station's land/sea type (see [Land/sea mask](#landsea-mask)). Default: `false`. It must be a JSON boolean: `"false"` (a string) is an error.
* **grib_id**: a list of key values that uniquely define the GRIB record.

Examples:

```
[
{ "harp_param":"T2m",
  "method":"bilin",
  "lsm":true,
  "grib_id":{ "shortName":"2t", "productDefinitionTemplateNumber":"0"}
},
{ "harp_param":"MAXT2m",
  "method":"bilin",
  "grib_id":{ "shortName":"2t", "productDefinitionTemplateNumber":"8", "typeOfStatisticalProcessing":"max"}
},
]
```

Note that in the first example the template number is added because Max/min T2m would have the same shortName, but different productDefinitionTemplateNumber (8). Without this specification the description would not be unique and the extracted value would depend on the order that the fields were found in the file.

### Multiple levels

The key values can also be lists. In this case, the fields will all be extracted. Typically, this would be for levels (pressure, height, model level...).

Examples:

```
{ "harp_param":"RH",
  "method":"bilin",
  "grib_id":{"shortName":"r", "productDefinitionTemplateNumber":"0",
             "typeOfLevel":"isobaricInhPa",
             "level":[ 50, 100, 250, 300, 600, 700, 800, 925, 950]}
},
```

### Combined fields

Some parameters are not available as a single GRIB record, but must be constructed from various fields. For instance wind speed from (u,v) components or total precipitation from sub-types.
For this, **grib_id** can contain the different fields in a list (**NOTE:** in this case the keys themselves form a list, not the values!). There are also two additional entries to the dict:

- **common**: the GRIB keys that the various fields should have in common, like pressure level etc.
- **function**: the method to combine the various fields. Currently, the possibilities are 
    - **vector_norm** (wind speed),
    - **vector_angle** (wind direction),
    - **sum** (precipitation sub-types).  

Future additions may include elevation-correction for T2m, dew point temperature (Magnus formula), ...

**Limitation:** combined fields assume that each GRIB file contains a single forecast date and lead time. The component fields are cached (one slot per parameter and level) and only combined after the whole file has been read, using the forecast date and lead time of the last matching record in the file. If a file contains several lead times, only one combined value per parameter is written, and it may mix components from different lead times or be stored under the wrong lead time. No warning is given. Single (direct) parameters are not affected. Until this is fixed, split such files into one file per lead time before processing (e.g. with `grib_copy -w step=6 in.grib2 out.grib2`, or `grib_copy in.grib2 'out_[step].grib2'`).

**Interpolation of components:** the components of a combined parameter are interpolated with the **method** and **lsm** of the combined parameter itself. A GRIB field that is used with different settings (e.g. 10u as a single parameter without `lsm`, and as a component of S10m with `lsm`) is interpolated once for each setting; this is logged at INFO level (`-d2`), once per file. (Previously, such a field was interpolated only once, with the settings of the parameter it matched first.)

Examples:

```
{ "harp_param":"Pcp",
  "method":"nearest",
  "grib_id":[ {"parameterNumber":"65"},
              {"parameterNumber":"66"},
              {"parameterNumber":"75"}
  ],
  "common":{ "productDefinitionTemplateNumber":"8",
             "typeOfStatisticalProcessing":"accum",
             "parameterCategory":"1"
  },
  "function":"sum"
},
```

### Macros

Values that are repeated in many parameters (pressure levels, template numbers, ...) can be defined once as a macro. The file is then an object with two entries:

```
{
"macros":{
   "$p_levels":[ 50, 100, 250, 300, 600, 700, 800, 925, 950],
   "$pdtn_base":"0"
},
"parameters":[
{ "harp_param":"T",
  "method":"bilin",
  "grib_id":{"shortName":"t", "productDefinitionTemplateNumber":"$pdtn_base",
             "typeOfLevel":"isobaricInhPa",
             "level":"$p_levels"}
}
]
}
```

* A macro name starts with `$`. Any string value in the parameters that is exactly a macro name is replaced by the macro's value, which may be a string, a number, a list or a dict (e.g. the list of components of a combined field in **grib_id**). Macros are not substituted inside longer strings.
* A string starting with `$` that is not a defined macro is an error.
* Macros can be overridden on the command line, without editing the file: `--macro p_levels=[500,850] --macro pdtn_base=1` (the leading `$` may be left out; in the shell, quote names that include it). A value starting with `[` or `{` is read as JSON, any other value as a string. In Python, pass `macros={"$p_levels": [500, 850]}` to `parse_grib_file` or `read_param_list`.
* A file with a plain list of parameters (no macros) still works.

## Tests

The tests use pytest and the small GRIB and clim files in `tests/data`:

    python3 -m pytest

`tests/data/baseline` holds the output of the code before the land/sea mask was added, for parameter lists without `lsm`; `tests/test_regression.py` checks that this output does not change. Only re-create it (`python3 tests/make_baseline.py`) when an output change is intended.
