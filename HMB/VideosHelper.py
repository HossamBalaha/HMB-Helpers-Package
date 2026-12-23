r'''
Helper module of the HMB Helpers Package covering videos helper.

'''

import cv2
import numpy as np

from HMB.ImagesHelper import _HasOpenCV  # Canonical OpenCV probe (single implementation).


class VideosHelper(object):
  r'''
  VideosHelper: Helpers for common video operations using OpenCV.

  Methods provided:
    - ReadVideo(videoPath)
    - WriteVideo(videoPath, frames, fps, frameSize, fourccType="mp4v")
    - ShowVideo(video, frameIndex)
    - ShowVideoFrames(video, frameIndexRange)
    - GetVideoFrames(video)
    - GetVideoFramesCount(video)
    - GetVideoFPS(video)
    - GetVideoFrameSize(video)
    - GetVideoFrameSizeString(video)
    - GetVideoDuration(video)
    - GetVideoFrame(video, frameIndex)
    - GetVideoFrameTime(video, frameIndex)
    - GetVideoFrameIndex(video, frameTime)
    - GetVideoFrameIndexRange(video, frameTimeRange)
    - GetVideoFrameTimeRange(video, frameIndexRange)
    - GetVideoFrameRange(video, frameIndexRange)

  Examples
  --------
  .. code-block:: python

    from HMB.VideosHelper import VideosHelper

    # VideosHelper: Helpers for common video operations using OpenCV.
    instance = VideosHelper()

    result = instance.ReadVideo(videoPath="path/to/input")
    print(result)

  '''

  def ReadVideo(self, videoPath):
    r'''
    Open a video file and return a cv2.VideoCapture object.

    Parameters:
      videoPath (str): Path to the video file.

    Returns:
      cv2.VideoCapture: Opened video capture object.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Open a video file and return a cv2.VideoCapture object.
      instance = VideosHelper()

      result = instance.ReadVideo(videoPath="path/to/input")
      print(result)

    '''

    video = cv2.VideoCapture(videoPath)
    # Surface an unreadable file instead of returning a dead capture object.
    if (not video.isOpened()):
      video.release()
      raise FileNotFoundError(f"Could not open video: {videoPath}")
    return video

  def WriteVideo(self, videoPath, frames, fps, frameSize, fourccType="mp4v"):
    r'''
    Write a sequence of frames to a video file.

    Parameters:
      videoPath (str): Output path for the video file.
      frames (Iterable): Sequence of frames (NumPy arrays) to write.
      fps (float): Frames per second.
      frameSize (tuple): (width, height) of the frames.
      fourccType (str): FourCC codec string (default "mp4v").

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Write a sequence of frames to a video file.
      instance = VideosHelper()

      instance.WriteVideo(
      videoPath="path/to/input",
      frames=[1, 2, 3],
      fps=16000,
      frameSize=(1, 2),
      )

    '''

    # fourccType can be: DIVX, XVID, MJPG, X264, WMV1, WMV2, I420.
    fourcc = cv2.VideoWriter_fourcc(*fourccType)
    video = cv2.VideoWriter(videoPath, fourcc, fps, frameSize)
    for frame in frames:
      video.write(frame)
    video.release()

  def ShowVideo(self, video, frameIndex):
    r'''
    Display a single frame from a video using OpenCV GUI (blocking until a key press).

    Parameters:
      video (cv2.VideoCapture): Video capture object.
      frameIndex (int): Index of the frame to display.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Display a single frame from a video using OpenCV GUI (blocking until a key press).
      instance = VideosHelper()

      instance.ShowVideo(
      video=None,
      frameIndex=1,
      )

    '''

    frame = self.GetVideoFrame(video, frameIndex)
    cv2.imshow("Frame", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

  def ShowVideoFrames(self, video, frameIndexRange):
    r'''
    Display multiple frames by index range.

    Parameters:
      video (cv2.VideoCapture): Video capture object.
      frameIndexRange (Iterable): Iterable of frame indices to display.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Display multiple frames by index range.
      instance = VideosHelper()

      instance.ShowVideoFrames(
      video=None,
      frameIndexRange=[1, 2, 3],
      )

    '''

    for frameIndex in frameIndexRange:
      self.ShowVideo(video, frameIndex)

  def GetVideoFrames(self, video):
    r'''
    Read all frames from an opened `cv2.VideoCapture` into a list.

    Parameters:
      video (cv2.VideoCapture): Opened video capture object.

    Returns:
      list: List of frames as NumPy arrays.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Read all frames from an opened `cv2.VideoCapture` into a list.
      instance = VideosHelper()

      result = instance.GetVideoFrames(video=None)
      print(result)

    '''

    frames = []
    while (True):
      success, frame = video.read()
      if (not success):
        break
      frames.append(frame)
    return frames

  def GetVideoFramesCount(self, video):
    r'''
    Get the total frame count of a video.

    Parameters:
      video (cv2.VideoCapture): Opened video capture object.

    Returns:
      int: Total number of frames (may be 0 for some live streams).

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Get the total frame count of a video.
      instance = VideosHelper()

      result = instance.GetVideoFramesCount(video=None)
      print(result)

    '''

    framesCount = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    return framesCount

  def GetVideoFPS(self, video):
    r'''
    Return the frames-per-second (FPS) rate for the video.

    Parameters:
      video (cv2.VideoCapture): Opened video capture object.

    Returns:
      float: FPS value.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Return the frames-per-second (FPS) rate for the video.
      instance = VideosHelper()

      result = instance.GetVideoFPS(video=None)
      print(result)

    '''

    fps = video.get(cv2.CAP_PROP_FPS)
    return fps

  def GetVideoFrameSize(self, video):
    r'''
    Get the video frame size as (width, height).

    Parameters:
      video (cv2.VideoCapture): Opened video capture object.

    Returns:
      tuple: (width, height) in pixels.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Get the video frame size as (width, height).
      instance = VideosHelper()

      result = instance.GetVideoFrameSize(video=None)
      print(result)

    '''

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return (width, height)

  def GetVideoFrameSizeString(self, video):
    r'''
    Return a human-readable frame size string like "640x480".

    Parameters:
      video (cv2.VideoCapture): Opened video capture object.

    Returns:
      str: Frame size string.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Return a human-readable frame size string like "640x480".
      instance = VideosHelper()

      result = instance.GetVideoFrameSizeString(video=None)
      print(result)

    '''

    (width, height) = self.GetVideoFrameSize(video)
    frameSizeString = str(width) + "x" + str(height)
    return frameSizeString

  def GetVideoDuration(self, video):
    r'''
    Estimate video duration in seconds using frame count and fps.

    Parameters:
      video (cv2.VideoCapture): Opened video capture object.

    Returns:
      float: Duration in seconds.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Estimate video duration in seconds using frame count and fps.
      instance = VideosHelper()

      result = instance.GetVideoDuration(video=None)
      print(result)

    '''

    framesCount = self.GetVideoFramesCount(video)
    fps = self.GetVideoFPS(video)
    duration = framesCount / fps
    return duration

  def GetVideoFrame(self, video, frameIndex):
    r'''
    Retrieve a specific frame by index from an opened video.

    Parameters:
      video (cv2.VideoCapture): Opened video capture object.
      frameIndex (int): Frame index.

    Returns:
      numpy.ndarray: Frame image array (BGR color by OpenCV convention).

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Retrieve a specific frame by index from an opened video.
      instance = VideosHelper()

      result = instance.GetVideoFrame(
      video=None,
      frameIndex=1,
      )
      print(result)

    '''

    video.set(cv2.CAP_PROP_POS_FRAMES, frameIndex)
    success, frame = video.read()
    return frame

  def GetVideoFrameTime(self, video, frameIndex):
    r'''
    Convert a frame index to its timestamp (in seconds) using FPS.

    Parameters:
      video (cv2.VideoCapture): Opened video capture object.
      frameIndex (int): Frame index.

    Returns:
      float: Timestamp in seconds.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Convert a frame index to its timestamp (in seconds) using FPS.
      instance = VideosHelper()

      result = instance.GetVideoFrameTime(
      video=None,
      frameIndex=1,
      )
      print(result)

    '''

    fps = self.GetVideoFPS(video)
    frameTime = frameIndex / fps
    return frameTime

  def GetVideoFrameIndex(self, video, frameTime):
    r'''
    Convert a timestamp (seconds) to a fractional frame index.

    Parameters:
      video (cv2.VideoCapture): Opened video capture object.
      frameTime (float): Timestamp in seconds.

    Returns:
      float: Frame index (may be fractional).

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Convert a timestamp (seconds) to a fractional frame index.
      instance = VideosHelper()

      result = instance.GetVideoFrameIndex(
      video=None,
      frameTime=0.5,
      )
      print(result)

    '''

    fps = self.GetVideoFPS(video)
    frameIndex = frameTime * fps
    return frameIndex

  def GetVideoFrameIndexRange(self, video, frameTimeRange):
    r'''
    Convert a list/iterable of timestamps to frame indices.

    Parameters:
      video (cv2.VideoCapture): Opened video capture object.
      frameTimeRange (Iterable): Iterable of timestamps in seconds.

    Returns:
      list: List of frame indices (may be fractional).

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Convert a list/iterable of timestamps to frame indices.
      instance = VideosHelper()

      result = instance.GetVideoFrameIndexRange(
      video=None,
      frameTimeRange=[1, 2, 3],
      )
      print(result)

    '''

    fps = self.GetVideoFPS(video)
    frameIndexRange = [frameTime * fps for frameTime in frameTimeRange]
    return frameIndexRange

  def GetVideoFrameTimeRange(self, video, frameIndexRange):
    r'''
    Convert a list/iterable of frame indices to timestamps.

    Parameters:
      video (cv2.VideoCapture): Opened video capture object.
      frameIndexRange (Iterable): Iterable of frame indices.

    Returns:
      list: List of timestamps in seconds.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Convert a list/iterable of frame indices to timestamps.
      instance = VideosHelper()

      result = instance.GetVideoFrameTimeRange(
      video=None,
      frameIndexRange=[1, 2, 3],
      )
      print(result)

    '''

    fps = self.GetVideoFPS(video)
    frameTimeRange = [frameIndex / fps for frameIndex in frameIndexRange]
    return frameTimeRange

  def GetVideoFrameRange(self, video, frameIndexRange):
    r'''
    Retrieve multiple frames by their indices and return them as a list.

    Parameters:
      video (cv2.VideoCapture): Opened video capture object.
      frameIndexRange (Iterable): Iterable of frame indices.

    Returns:
      list: List of frames as NumPy arrays.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Retrieve multiple frames by their indices and return them as a list.
      instance = VideosHelper()

      result = instance.GetVideoFrameRange(
      video=None,
      frameIndexRange=[1, 2, 3],
      )
      print(result)

    '''

    frames = []
    for frameIndex in frameIndexRange:
      frame = self.GetVideoFrame(video, frameIndex)
      frames.append(frame)
    return frames

  def GetVideoMetadata(self, videoPath):
    r'''
    Read the metadata of a video file into a single dictionary.

    Opens the file with OpenCV and returns width, height, frame count, frames
    per second, codec fourcc string, and duration in seconds. This is the
    single-call replacement for repeated ``cap.get`` chains.

    Parameters:
      videoPath (str): Path to the video file.

    Returns:
      dict: Keys "width", "height", "frameCount", "fps", "codec", "durationSeconds".
      Unreadable files return a dict with "error" set instead of raising.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      videos = VideosHelper()
      meta = videos.GetVideoMetadata("clip.mp4")
      print(meta)

    '''

    # Open the capture and validate it.
    capture = cv2.VideoCapture(videoPath)
    if (not capture.isOpened()):
      capture.release()
      return {"error": f"Could not open video: {videoPath}"}
    # Read every property once.
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frameCount = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
    # Decode the fourcc integer into its four characters.
    codec = "".join([chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)]).strip()
    capture.release()
    # Duration follows from count and rate; guard against a zero fps.
    duration = (frameCount / fps) if (fps and fps > 0) else 0.0
    return {
      "width"          : width,
      "height"         : height,
      "frameCount"     : frameCount,
      "fps"            : float(fps),
      "codec"          : codec,
      "durationSeconds": round(duration, 3),
    }

  def ResizeVideo(self, inputPath, outputPath, targetSize, fps=None, fourccType="mp4v"):
    r'''
    Re-encode a video at a new resolution.

    Reads the input frame by frame, resizes each frame to ``targetSize``
    (width, height), and writes the result with the requested codec. The
    original frame rate is preserved unless ``fps`` overrides it.

    Parameters:
      inputPath (str): Path to the source video.
      outputPath (str): Destination path for the resized video.
      targetSize (tuple): (width, height) of the output frames.
      fps (float, Optional): Output frame rate; the source rate when None. Default is None.
      fourccType (str, Optional): OpenCV fourcc codec string. Default is "mp4v".

    Returns:
      str: The path the video was written to.

    Raises:
      FileNotFoundError: If the source video cannot be opened.
      RuntimeError: If the output writer cannot be created.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Re-encode a video at a new resolution.
      instance = VideosHelper()

      result = instance.ResizeVideo(
      inputPath="path/to/input",
      outputPath="output",
      targetSize=256,
      )
      print(result)

    '''

    # Open and validate the source.
    reader = cv2.VideoCapture(inputPath)
    if (not reader.isOpened()):
      reader.release()
      raise FileNotFoundError(f"Could not open video: {inputPath}")
    # Fall back to the source frame rate when none is given.
    effectiveFps = fps if (fps is not None) else reader.get(cv2.CAP_PROP_FPS)
    if (not effectiveFps or effectiveFps <= 0):
      effectiveFps = 30.0
    # Create the writer and validate it.
    writer = cv2.VideoWriter(outputPath, cv2.VideoWriter_fourcc(*fourccType), effectiveFps, tuple(targetSize))
    if (not writer.isOpened()):
      reader.release()
      writer.release()
      raise RuntimeError(f"Could not create video writer for: {outputPath}")
    # Transcode frame by frame.
    while (True):
      ok, frame = reader.read()
      if (not ok):
        break
      writer.write(cv2.resize(frame, tuple(targetSize)))
    reader.release()
    writer.release()
    return outputPath

  def ConcatenateVideos(self, videoPaths, outputPath, fourccType="mp4v"):
    r'''
    Concatenate videos with identical frame size and rate into one file.

    Videos are appended in the given order. The first video's frame size and
    rate define the output; every input must match, which is the format the
    package's own writers produce.

    Parameters:
      videoPaths (sequence): Paths of the videos to concatenate, in order.
      outputPath (str): Destination path for the combined video.
      fourccType (str, Optional): OpenCV fourcc codec string. Default is "mp4v".

    Returns:
      str: The path the video was written to.

    Raises:
      ValueError: If fewer than two videos are given or the formats differ.
      FileNotFoundError: If any video cannot be opened.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import VideosHelper

      # Concatenate videos with identical frame size and rate into one file.
      instance = VideosHelper()

      result = instance.ConcatenateVideos(
      videoPaths=[1, 2, 3],
      outputPath="output",
      )
      print(result)

    '''

    # At least two videos are needed to concatenate.
    if (len(videoPaths) < 2):
      raise ValueError("At least two videos are required to concatenate")
    # Validate every input up front.
    readers = []
    for path in videoPaths:
      reader = cv2.VideoCapture(path)
      if (not reader.isOpened()):
        for opened in readers:
          opened.release()
        reader.release()
        raise FileNotFoundError(f"Could not open video: {path}")
      readers.append(reader)
    # The first video defines the output format.
    width = int(readers[0].get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(readers[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = readers[0].get(cv2.CAP_PROP_FPS) or 30.0
    for reader in readers[1:]:
      if (int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)) != width or int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)) != height):
        for opened in readers:
          opened.release()
        raise ValueError("All videos must share the same frame size to concatenate")
    # Write every frame of every reader in order.
    writer = cv2.VideoWriter(outputPath, cv2.VideoWriter_fourcc(*fourccType), fps, (width, height))
    for reader in readers:
      while (True):
        ok, frame = reader.read()
        if (not ok):
          break
        writer.write(frame)
      reader.release()
    writer.release()
    return outputPath


if __name__ == "__main__":
  # Use the shared SafeCall from HMB.LoggingHelper (single canonical implementation).
  from HMB.LoggingHelper import SafeCall as _SafeCallDemo


  def SafeCall(name, fn, *args, **kwargs):
    r'''
    Demo wrapper delegating to HMB.LoggingHelper.SafeCall.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import SafeCall

      # Demo wrapper delegating to HMB.LoggingHelper.SafeCall.
      SafeCall(
      name=None,
      fn=lambda x: x,
      )

    '''
    return _SafeCallDemo(name, fn, *args, **kwargs)


  # Lightweight MockVideo to avoid depending on actual cv2.VideoCapture for demos.
  class MockVideo:
    r'''
    MockVideo: building block of the HMB Helpers Package.

    This class implements one self-contained component. Public methods: read, set, get.

    Examples
    --------
    .. code-block:: python

      from HMB.VideosHelper import MockVideo

      # MockVideo: building block of the HMB Helpers Package.
      instance = MockVideo(frames=None)

      result = instance.read()
      print(result)

    '''

    def __init__(self, frames, fps=30.0):
      r'''
      Initialize the instance.

      Parameters:
        frames (Any): Value supplied by the caller.
        fps (Any, Optional): Value supplied by the caller. Default is 30.0.

      Examples
      --------
      .. code-block:: python

        from HMB.VideosHelper import MockVideo

        # Initialize the mock video instance.
        instance = MockVideo(frames=None)
        print(instance)

      '''
      self._frames = list(frames)
      self._fps = float(fps)
      self._pos = 0

    def read(self):
      r'''
      Execute ``read``.

      This helper performs one focused task used by the package's pipelines.

      Returns:
        a sequence.

      Examples
      --------
      .. code-block:: python

        from HMB.VideosHelper import MockVideo

        # Execute ``read``.
        instance = MockVideo(frames=None)

        result = instance.read()
        print(result)

      '''

      if self._pos < len(self._frames):
        f = self._frames[self._pos]
        self._pos += 1
        return True, f
      return False, None

    def set(self, prop, value):
      r'''
      Execute ``set``.

      This helper performs one focused task used by the package's pipelines.

      Parameters:
        prop (object): Required.
        value (object): Required.

      Returns:
        None. The procedure only produces side effects.

      Examples
      --------
      .. code-block:: python

        from HMB.VideosHelper import MockVideo

        # Execute ``set``.
        instance = MockVideo(frames=None)

        instance.set(
        prop=None,
        value=None,
        )

      '''

      # Only support setting frame position.
      if prop == 1 or getattr(prop, "name", None) == "CAP_PROP_POS_FRAMES":
        try:
          self._pos = int(value)
        except Exception:
          self._pos = 0

    def get(self, prop):
      r'''
      Execute ``get``.

      This helper performs one focused task used by the package's pipelines.

      Parameters:
        prop (object): Required.

      Returns:
        one of: a computed value; an int; constant (int).

      Examples
      --------
      .. code-block:: python

        from HMB.VideosHelper import MockVideo

        # Execute ``get``.
        instance = MockVideo(frames=None)

        result = instance.get(prop=None)
        print(result)

      '''

      # Map common CAP_PROP_* codes that OpenCV uses; use numeric constants if available.
      # We will accept integer codes for CAP_PROP_FRAME_COUNT=7, CAP_PROP_FPS=5, CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4.
      try:
        code = int(prop)
      except Exception:
        code = None
      # Common OpenCV property codes.
      if (code == 7):  # CAP_PROP_FRAME_COUNT.
        return len(self._frames)
      if (code == 5):  # CAP_PROP_FPS.
        return self._fps
      if (code == 3):  # CAP_PROP_FRAME_WIDTH.
        # Assume frames are numpy arrays HxWxC.
        if (len(self._frames) > 0):
          return self._frames[0].shape[1]
        return 0
      if (code == 4):  # CAP_PROP_FRAME_HEIGHT.
        if (len(self._frames) > 0):
          return self._frames[0].shape[0]
        return 0
      # Fallback.
      return 0


  vh = VideosHelper()

  # Create a few dummy frames (small RGB images).
  frames = [np.zeros((10, 16, 3), dtype=np.uint8) + i for i in range(3)]
  mock = MockVideo(frames, fps=10.0)

  SafeCall("GetVideoFramesCount", vh.GetVideoFramesCount, mock)
  SafeCall("GetVideoFPS", vh.GetVideoFPS, mock)
  SafeCall("GetVideoFrameSize", vh.GetVideoFrameSize, mock)
  SafeCall("GetVideoFrameSizeString", vh.GetVideoFrameSizeString, mock)
  SafeCall("GetVideoDuration", vh.GetVideoDuration, mock)
  SafeCall("GetVideoFrame", vh.GetVideoFrame, mock, 1)
  SafeCall("GetVideoFrameTime", vh.GetVideoFrameTime, mock, 2)
  SafeCall("GetVideoFrameIndex", vh.GetVideoFrameIndex, mock, 0.5)
  SafeCall("GetVideoFrameIndexRange", vh.GetVideoFrameIndexRange, mock, [0.0, 0.5, 1.0])
  SafeCall("GetVideoFrameTimeRange", vh.GetVideoFrameTimeRange, mock, [0, 1, 2])
  SafeCall("GetVideoFrameRange", vh.GetVideoFrameRange, mock, [0, 1])

  # GetVideoFrames: will exhaust the mock read cursor; create a fresh mock to test.
  mock2 = MockVideo(frames, fps=10.0)
  SafeCall("GetVideoFrames", vh.GetVideoFrames, mock2)

  # Attempt to call WriteVideo (may require cv2.VideoWriter and filesystem access) - guarded.
  try:
    SafeCall("WriteVideo (to /tmp/test.mp4)", vh.WriteVideo, "hmb_test_video.mp4", frames, 10.0, (16, 10), "mp4v")
  except Exception as e:
    print("WriteVideo skipped:", type(e).__name__, e)

  print("VideosHelper demo completed.")


def ExtractFrames(videoPath, everyNFrames=1, maxFrames=None, indices=None):
  r'''
  Sample frames from a video: strided, capped, or by explicit index list.

  Parameters:
    videoPath (str): Path to the video file.
    everyNFrames (int, optional): Keep every Nth frame. Default is 1.
    maxFrames (int, optional): Stop after this many frames. Default is
    ``None`` (no cap).
    indices (list, optional): Explicit frame indices to grab (overrides
    ``everyNFrames``). Default is ``None``.

  Returns:
    dict: ``{"frames": [ndarrays], "frameCount", "fps", "size"}``.

  Raises:
    ValueError: If the video cannot be opened or OpenCV is unavailable.

  Examples
  --------
  .. code-block:: python

    from HMB.VideosHelper import ExtractFrames

    # Requires OpenCV; raises a clear ValueError otherwise.
    try:
      ExtractFrames("missing.mp4", everyNFrames=4)
    except ValueError as e:
      print("requires OpenCV" in str(e) or "could not open" in str(e))  # True

  '''
  if (not _HasOpenCV()):
    raise ValueError("ExtractFrames requires OpenCV (pip install hmb-helpers[cv]).")
  capture = cv2.VideoCapture(videoPath)
  if (not capture.isOpened()):
    capture.release()
    raise ValueError(f"ExtractFrames could not open {videoPath!r}.")
  frames = []
  index = 0
  wanted = set(int(i) for i in indices) if (indices is not None) else None
  while (True):
    ok, frame = capture.read()
    if (not ok):
      break
    keep = (index in wanted) if (wanted is not None) else (index % everyNFrames == 0)
    if (keep):
      frames.append(frame)
      if (maxFrames is not None and len(frames) >= maxFrames):
        break
    index += 1
  fps = capture.get(cv2.CAP_PROP_FPS)
  size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
  capture.release()
  return {"frames": frames, "frameCount": index, "fps": fps, "size": size}


def GetFrameAtTime(videoPath, timeSeconds, fpsHint=None):
  r'''
  Seek to a timestamp and read exactly one frame.

  Parameters:
    videoPath (str): Path to the video file.
    timeSeconds (float): Target timestamp in seconds.
    fpsHint (float, optional): Fallback FPS when the file reports 0.
    Default is ``None``.

  Returns:
    dict: ``{"frame": ndarray or None, "index", "timeSeconds"}``.

  Raises:
    ValueError: If the video cannot be opened or the timestamp is negative.

  Examples
  --------
  .. code-block:: python

    from HMB.VideosHelper import GetFrameAtTime
    GetFrameAtTime("nonexistent.mp4", 1.0)

  '''
  if (not _HasOpenCV()):
    raise ValueError("GetFrameAtTime requires OpenCV (pip install hmb-helpers[cv]).")
  if (timeSeconds < 0):
    raise ValueError("GetFrameAtTime requires a non-negative timestamp.")
  capture = cv2.VideoCapture(videoPath)
  if (not capture.isOpened()):
    capture.release()
    raise ValueError(f"GetFrameAtTime could not open {videoPath!r}.")
  fps = capture.get(cv2.CAP_PROP_FPS)
  if ((not fps or fps <= 0) and fpsHint):
    fps = fpsHint
  if (not fps or fps <= 0):
    fps = 30.0  # last-resort default; keeps the seek finite.
  targetIndex = int(round(timeSeconds * fps))
  capture.set(cv2.CAP_PROP_POS_FRAMES, targetIndex)
  ok, frame = capture.read()
  capture.release()
  return {"frame": frame if ok else None, "index": targetIndex, "timeSeconds": float(timeSeconds)}


def CreateVideoFromImages(images, outputPath, fps=24, isColor=True):
  r'''
  Write an image sequence to an mp4 file.

  Parameters:
    images (list): Frames as numpy arrays (all the same shape).
    outputPath (str): Destination file path (``.mp4``).
    fps (int, optional): Output frame rate. Default is 24.
    isColor (bool, optional): Write color frames. Default is ``True``.

  Returns:
    dict: ``{"path", "frameCount", "size"}``.
  Raises:
  Examples
  --------
  .. code-block:: python

    from HMB.VideosHelper import CreateVideoFromImages
    CreateVideoFromImages([], "x.mp4")

  '''
  import numpy as np
  if (not _HasOpenCV()):
    raise ValueError("CreateVideoFromImages requires OpenCV (pip install hmb-helpers[cv]).")
  if (not images):
    raise ValueError("CreateVideoFromImages needs at least one frame.")
  first = np.asarray(images[0])
  height, width = first.shape[0], first.shape[1]
  writer = cv2.VideoWriter(outputPath, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height), isColor)
  if (not writer.isOpened()):
    raise ValueError(f"CreateVideoFromImages could not open {outputPath!r} for writing.")
  count = 0
  for frame in images:
    arr = np.asarray(frame)
    if (arr.shape[0] != height or arr.shape[1] != width):
      continue
    writer.write(arr)
    count += 1
  writer.release()
  return {"path": outputPath, "frameCount": count, "size": (width, height)}
