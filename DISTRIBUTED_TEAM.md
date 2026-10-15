# Distributed 3DLOD review

The owner's `outputs/team` directory is the master dataset. Do not combine whole
output directories from different computers. Each reviewer receives a portable
package containing the application, the cached state for only their assigned
recordings, and the existing reviews for those recordings. They return a small
result ZIP containing only frames changed after the package was created.

GitHub stores the source code and documentation. It does not store `outputs`,
MCAP files, virtual environments, passwords, or result ZIPs. Share those large
files through an external drive or a private file service.

## Owner: make a package

Stop the master server while creating packages. Run this from the project root,
replacing the names and paths:

```bash
python -m auto_labeling team-worker-package \
  --worker member-1 \
  --recording data_collection_0.mcap \
  --recording data_collection_1.mcap \
  --data /path/to/all/mcaps \
  --cache outputs/team \
  --destination packages/member-1 \
  --zip
```

The MCAPs are omitted by default because they are large. Give the reviewer the
package ZIP plus exactly the two MCAP files listed in its `data` text file. Add
`--include-mcaps` only when you want the MCAPs copied into the package and have
enough free disk space.

Create six packages with disjoint pairs. Do not create a second package for the
same recording after that reviewer has started. With 13 recordings, six people
can cover 12 and the owner can retain the last recording for final review.

## Reviewer: run on Linux or Windows

Extract the package to a normal writable folder. Copy the two assigned MCAP
files into its `data` folder without renaming them.

- Linux: run `./start_linux.sh`.
- Windows: double-click `start_windows.bat`.

The first start creates a local virtual environment and installs dependencies,
so Python 3 and internet access are needed once. Open
`http://127.0.0.1:8767`. The application shows only the assigned recordings.
All saves remain in that package's `outputs/team` folder.

When finished, stop the server and export the changed reviews:

```bash
# Linux
.venv/bin/python -m auto_labeling team-results-export --project . --destination member-1-results.zip

# Windows Command Prompt
.venv\Scripts\python.exe -m auto_labeling team-results-export --project . --destination member-1-results.zip
```

Send only that result ZIP to the owner. Keep the original package until the
owner confirms a successful import.

## Owner: check and merge results

Put a returned ZIP outside `outputs`. First run the conflict check:

```bash
python -m auto_labeling team-results-import member-1-results.zip --cache outputs/team
```

If the report shows the expected worker and `ready` count, apply it:

```bash
python -m auto_labeling team-results-import member-1-results.zip --cache outputs/team --apply
```

Apply creates an automatic backup under `outputs/team/import_backups`, updates
the canonical review database and JSON, and regenerates the affected KITTI
files. Importing the same ZIP again is safe and reports the frames as already
imported. If the master copy of a frame changed since packaging, import stops
and lists the conflict instead of overwriting either version.

## Final review

Run the master server against all MCAPs and use the existing recordings and
frame navigation. Frames without corrections can be left unchanged. Saving a
corrected frame creates a new revision and rematerializes its KITTI output.

## Rules that preserve continuity

1. One owner keeps the master `outputs/team` directory.
2. One recording belongs to one reviewer during a review round.
3. Never use Git, OneDrive, Dropbox, or file copy to merge live SQLite/output
   folders from multiple computers.
4. Transfer result ZIPs and merge them with `team-results-import`.
5. Do not rename MCAP files. Recording identity is derived from the filename.
6. Stop a local server before moving, copying, or exporting its package.

## Likely setup problems

- A missing or renamed MCAP produces an explicit assigned-file error.
- Windows may not have the `py` launcher; install current 64-bit Python and
  enable the launcher during setup.
- Dependency installation needs internet access and several gigabytes of free
  space. The optional camera detector also needs its extra model dependencies.
- Camera projection requires the original MCAP topics and static calibration.
- Do not use a network drive for the live SQLite database. Work locally and
  transfer result ZIPs after stopping the server.
