Video Distorter - local AI video distortion (Windows)

Build the exe on GitHub (free): new repo, upload app.py + requirements.txt,
create .github/workflows/build.yml (Add file > Create new file), wait for the
Actions build, download the VideoDistorter-windows artifact, unzip, run
VideoDistorter.exe (keep the folder together).

Open a video, set Weirdness (same slider as Still Life) and Length, press Generate.
The first run downloads the SD-Turbo model (~2 GB), then it works offline.
Output is 512 px on the longest side. NVIDIA GPU strongly recommended.#


Made with Claude AI by the way :)
