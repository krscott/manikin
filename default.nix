{
  buildPythonPackage,
  lib,
  pythonOlder,
  pytestCheckHook,
  ffmpeg_8-headless,
  numpy,
  opencv4,
  pillow,
  python-multipart,
  sam-3d-body,
  scipy,
  segno,
  setproctitle,
  setuptools,
  starlette,
  torch,
  uvicorn,
  httpx,
}:
buildPythonPackage {
  name = "manikin";
  src = lib.cleanSource ./.;
  pyproject = true;
  disabled = pythonOlder "3.13";

  nativeBuildInputs = [ setuptools ];

  propagatedBuildInputs = [
    numpy
    opencv4
    pillow
    python-multipart
    sam-3d-body
    scipy
    segno
    setproctitle
    starlette
    torch
    uvicorn
  ];

  # The ffmpeg that OpenCV links, so only its small bin output is added.
  makeWrapperArgs = [
    "--prefix"
    "PATH"
    ":"
    "${lib.getBin ffmpeg_8-headless}/bin"
  ];

  # Isolate the CLI before Python fixup adds the packaged dependency paths.
  postInstall = ''
    sed -i '1s/$/ -I/' "$out/bin/manikin"
  '';

  nativeCheckInputs = [
    ffmpeg_8-headless
    httpx
    pytestCheckHook
  ];

  # Integration tests need the installed executable; gpu and blender tests are manual.
  disabledTestMarks = [
    "integration"
    "gpu"
    "blender"
  ];

  pythonImportsCheck = [ "manikin" ];

  meta = {
    mainProgram = "manikin";
    description = "Capture poses and animations from phone photos and videos for Blender Rigify rigs";
    license = lib.licenses.agpl3Plus;
  };
}
