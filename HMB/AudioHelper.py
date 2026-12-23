r'''
Helper module of the HMB Helpers Package covering audio helper.

'''

import numpy as np
import os  # Standard library for file and directory operations.


class AudiosHelper(object):
  r'''
  AudiosHelper: Convenience methods for audio I/O and feature extraction.

  This helper provides wrappers around librosa and spafe feature extractors
  as well as parselmouth-based voice feature extraction. Methods try to be
  thin wrappers and keep the original behavior; spafe-based methods accept
  a sample-rate (sr / fs) and forward it to the underlying library.

  Notes:
    - Librosa is used for audio I/O and many feature extractions.
    - Spafe is used for additional feature extractions not covered by librosa.
    - You can install librosa and spafe via pip if not already installed: `pip install librosa spafe praat-parselmouth`

  Examples
  --------
  .. code-block:: python

    from HMB.AudioHelper import AudiosHelper

    # AudiosHelper: Convenience methods for audio I/O and feature extraction.
    instance = AudiosHelper()

    result = instance.GetDuration(filePath="path/to/input")
    print(result)

  '''

  def GetDuration(self, filePath):
    r'''
    Get the duration (in seconds) of an audio file.

    Parameters:
      filePath (str): Path to the audio file.

    Returns:
      float: Duration in seconds as reported by librosa.

    References:
      - Librosa get_duration documentation: https://librosa.org/doc/latest/api/generated/librosa.get_duration.html

    Examples
    --------
    .. code-block:: python

      from HMB.AudioHelper import AudiosHelper

      # Get the duration (in seconds) of an audio file.
      instance = AudiosHelper()

      result = instance.GetDuration(filePath="path/to/input")
      print(result)

    '''

    import librosa

    # Query librosa for the duration of the file.
    # Return result.
    return librosa.get_duration(filename=filePath)

  def GetSegmentDuration(self, y, sr, roundTo=3):
    r'''
    Compute the duration of an audio signal array.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate of ``y`` (Hz).
      roundTo (int): Number of decimals to round the result to (default 3).

    Returns:
      float: Rounded duration in seconds.

    References:
      - Librosa get_duration documentation: https://librosa.org/doc/latest/api/generated/librosa.get_duration.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute the duration of an audio signal array.
      instance = AudiosHelper()

      result = instance.GetSegmentDuration(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa

    # Compute and return the rounded duration using librosa.
    # Return result.
    return round(librosa.get_duration(y=y, sr=sr), roundTo)

  def Load(self, filePath, conversionType=True, offset=0, segmentDuration=1, isReversed=False):
    r'''
    Load an audio file segment using librosa.

    Parameters:
      filePath (str): Path to the audio file.
      conversionType (bool): If True, force mono. Matches librosa's `mono` parameter.
      offset (float): Start reading after this time (in seconds).
      segmentDuration (float): Duration to load (in seconds). If 0 or None, librosa loads full file.
      isReversed (bool): If True, reverse the returned signal (y[::-1]).

    Returns:
      tuple: (y, sr) where y is a 1-D numpy array and sr is the sampling rate (int).
        - numpy.ndarray: Audio time series.
        - int: Sampling rate of ``y``.

    References:
      - Librosa load documentation: https://librosa.org/doc/latest/api/generated/librosa.load.html

    Examples
    --------
    .. code-block:: python

      from HMB.AudioHelper import AudiosHelper

      # Load an audio file segment using librosa.
      instance = AudiosHelper()

      result = instance.Load(filePath="path/to/input")
      print(result)

    '''

    import librosa

    if (segmentDuration is None or segmentDuration <= 0):
      # Load full file if duration is None or non-positive.
      segmentDuration = None

    # Load the requested portion of the file using librosa.
    y, sr = librosa.load(filePath, mono=conversionType, offset=offset, duration=segmentDuration)
    # Reverse the audio if requested.
    if (isReversed):
      # Reverse audio array.
      y = y[::-1]
    # Return the audio and sampling rate.
    # Return result.
    return y, sr

  def GetSTFT(self, y):
    r'''
    Compute the short-time Fourier transform (STFT) of a signal.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.

    Returns:
      numpy.ndarray: Complex-valued STFT matrix as returned by librosa.stft.

    References:
      - Librosa STFT: https://librosa.org/doc/latest/api/generated/librosa.stft.html
      - General STFT description: short-time Fourier transform literature.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute the short-time Fourier transform (STFT) of a signal.
      instance = AudiosHelper()

      result = instance.GetSTFT(y=np.zeros((4, 4)))
      print(result)

    '''

    import librosa

    # Compute and return the STFT using librosa.
    # Return result.
    return librosa.stft(y)

  def GetAbsoluteSTFT(self, y):
    r'''
    Compute the magnitude (absolute value) spectrogram from the STFT.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.

    Returns:
      numpy.ndarray: Magnitude spectrogram (non-negative floats).

    References:
      - STFT magnitude and spectrogram conversions (librosa).

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute the magnitude (absolute value) spectrogram from the STFT.
      instance = AudiosHelper()

      result = instance.GetAbsoluteSTFT(y=np.zeros((4, 4)))
      print(result)

    '''

    # Compute and return the magnitude spectrogram.
    # Return result.
    return np.abs(self.GetSTFT(y))

  def GetHarmonicEffect(self, y):
    r'''
    Extract the harmonic component of a signal using librosa.effects.harmonic.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.

    Returns:
      numpy.ndarray: Harmonic component of the signal.

    References:
      - Librosa harmonic/percussive separation: https://librosa.org/doc/latest/api/generated/librosa.effects.harmonic.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Extract the harmonic component of a signal using librosa.effects.harmonic.
      instance = AudiosHelper()

      result = instance.GetHarmonicEffect(y=np.zeros((4, 4)))
      print(result)

    '''

    import librosa

    # Extract and return the harmonic component.
    # Return result.
    return librosa.effects.harmonic(y)

  def GetPercussiveEffect(self, y):
    r'''
    Extract the percussive component of a signal using librosa.effects.percussive.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.

    Returns:
      numpy.ndarray: Percussive component of the signal.

    References:
      - Librosa harmonic/percussive separation: https://librosa.org/doc/latest/api/generated/librosa.effects.percussive.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Extract the percussive component of a signal using librosa.effects.percussive.
      instance = AudiosHelper()

      result = instance.GetPercussiveEffect(y=np.zeros((4, 4)))
      print(result)

    '''

    import librosa

    # Extract and return the percussive component.
    # Return result.
    return librosa.effects.percussive(y)

  def GetSlaneyMFCC(self, y, sr=22050, nMFCC=None):
    r'''
    Compute Slaney-style MFCCs using librosa.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate of ``y`` (Hz). Default is 22050.
      nMFCC (int, optional): Number of MFCC coefficients to return. If None uses librosa default.

    Returns:
      numpy.ndarray: MFCC matrix (n_mfcc x frames).

    References:
      - MFCC background and Slaney implementation: Milner & Shao (2006) and Librosa MFCC docs.
      - Librosa mfcc: https://librosa.org/doc/latest/api/generated/librosa.feature.mfcc.html
      - Milner, B., & Shao, X. (2006). Clean speech reconstruction from MFCC vectors and fundamental frequency using an integrated front-end.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute Slaney-style MFCCs using librosa.
      instance = AudiosHelper()

      result = instance.GetSlaneyMFCC(y=np.zeros((4, 4)))
      print(result)

    '''

    import librosa.feature

    # Compute MFCC using Slaney configuration and return the result.
    if (nMFCC):
      # Return MFCC with specified number of coefficients.
      return librosa.feature.mfcc(y=y, sr=sr, dct_type=2, n_mfcc=nMFCC)
    # Return MFCC with default number of coefficients.
    return librosa.feature.mfcc(y=y, sr=sr, dct_type=2, n_mfcc=20)

  def GetMeanSlaneyMFCC(self, y, sr, nMFCC=None):
    r'''
    Compute the mean (per-coefficient) Slaney MFCC over time.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate of ``y`` (Hz).
      nMFCC (int, optional): Number of MFCC coefficients to average.

    Returns:
      numpy.ndarray: 1-D array of length ``n_mfcc`` containing the mean over frames.

    References:
      - Librosa MFCC and averaging practices: https://librosa.org/doc/latest/api/generated/librosa.feature.mfcc.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute the mean (per-coefficient) Slaney MFCC over time.
      instance = AudiosHelper()

      result = instance.GetMeanSlaneyMFCC(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    # Compute MFCCs and return their per-coefficient mean over time.
    # Return result.
    return np.mean(self.GetSlaneyMFCC(y, sr=sr, nMFCC=nMFCC).T, axis=0)

  def GetHtkMFCC(self, y, sr, nMFCC=None):
    r'''
    Compute HTK-style MFCCs using librosa with dct_type=3.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate of ``y`` (Hz).
      nMFCC (int, optional): Number of MFCC coefficients to return.

    Returns:
      numpy.ndarray: MFCC matrix (n_mfcc x frames).

    References:
      - HTK MFCC conventions (DCT type 3) and Librosa MFCC settings.
      - Librosa mfcc: https://librosa.org/doc/latest/api/generated/librosa.feature.mfcc.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute HTK-style MFCCs using librosa with dct_type=3.
      instance = AudiosHelper()

      result = instance.GetHtkMFCC(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute MFCC using HTK configuration and return the result.
    if (nMFCC):
      # Return HTK MFCC with specified number of coefficients.
      return librosa.feature.mfcc(y=y, sr=sr, dct_type=3, n_mfcc=nMFCC)
    # Return HTK MFCC with default number of coefficients.
    return librosa.feature.mfcc(y=y, sr=sr, dct_type=3)

  def GetMeanHtkMFCC(self, y, sr, nMFCC=None):
    r'''
    Return mean HTK MFCC coefficients across time.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate of ``y`` (Hz).
      nMFCC (int, optional): Number of MFCC coefficients to average.

    Returns:
      numpy.ndarray: 1-D array with mean HTK MFCC coefficients.

    References:
      - HTK MFCC conventions and Librosa documentation.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean HTK MFCC coefficients across time.
      instance = AudiosHelper()

      result = instance.GetMeanHtkMFCC(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    # Compute HTK MFCCs and return per-coefficient mean over time.
    # Return result.
    return np.mean(self.GetHtkMFCC(y, sr=sr, nMFCC=nMFCC).T, axis=0)

  def GetMeanChroma(self, y, sr):
    r'''
    Compute mean chroma_stft features across time.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate of ``y`` (Hz).

    Returns:
      numpy.ndarray: 1-D array with 12 chroma mean values.

    References:
      - Chroma feature analysis: Ellis (2007). See Librosa chroma_stft docs.
      - Librosa chroma_stft: https://librosa.org/doc/latest/api/generated/librosa.feature.chroma_stft.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean chroma_stft features across time.
      instance = AudiosHelper()

      result = instance.GetMeanChroma(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute chroma STFT and return mean across frames.
    # Return result.
    return np.mean(librosa.feature.chroma_stft(y=y, sr=sr).T, axis=0)

  def GetMeanChromaSTFT(self, y, sr):
    r'''
    Compute mean chroma using the magnitude STFT as input.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean chroma vector.

    References:
      - Chroma via STFT: Librosa documentation and chroma literature.
      - Librosa chroma_stft: https://librosa.org/doc/latest/api/generated/librosa.feature.chroma_stft.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean chroma using the magnitude STFT as input.
      instance = AudiosHelper()

      result = instance.GetMeanChromaSTFT(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute magnitude STFT for chroma computation.
    stft = self.GetAbsoluteSTFT(y)
    # Compute and return chroma from magnitude STFT.
    # Return result.
    return np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, axis=0)

  def GetMeanChromaCqt(self, y, sr):
    r'''
    Compute mean chroma from the constant-Q transform.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean chroma vector from CQT.

    References:
      - Chroma CQT implementation: Librosa chroma_cqt docs.
      - Muller, M. & Ewert, S. (2011) Chroma Toolbox reference.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean chroma from the constant-Q transform.
      instance = AudiosHelper()

      result = instance.GetMeanChromaCqt(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute and return chroma CQT mean across frames.
    # Return result.
    return np.mean(librosa.feature.chroma_cqt(y=y, sr=sr).T, axis=0)

  def GetMeanChromaCens(self, y, sr):
    r'''
    Compute chroma CENS mean across frames.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean chroma CENS vector.

    References:
      - Chroma CENS method: Chroma Toolbox and related publications.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute chroma CENS mean across frames.
      instance = AudiosHelper()

      result = instance.GetMeanChromaCens(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute and return chroma CENS mean across frames.
    # Return result.
    return np.mean(librosa.feature.chroma_cens(y=y, sr=sr).T, axis=0)

  def GetMeanMelSpectrogram(self, y, sr):
    r'''
    Compute mean Mel spectrogram across time.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean Mel spectrogram vector across frames.

    References:
      - Librosa melspectrogram: https://librosa.org/doc/latest/api/generated/librosa.feature.melspectrogram.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean Mel spectrogram across time.
      instance = AudiosHelper()

      result = instance.GetMeanMelSpectrogram(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute and return mean mel spectrogram over time.
    # Return result.
    return np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)

  def GetMeanSpectralContrast(self, y, sr):
    r'''
    Compute mean spectral contrast across time.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean spectral contrast vector across frames.

    References:
      - Spectral contrast: Jiang et al. (2002). See Librosa spectral_contrast docs.
      - Librosa spectral_contrast: https://librosa.org/doc/latest/api/generated/librosa.feature.spectral_contrast.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean spectral contrast across time.
      instance = AudiosHelper()

      result = instance.GetMeanSpectralContrast(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute and return mean spectral contrast across frames.
    # Return result.
    return np.mean(librosa.feature.spectral_contrast(y=y, sr=sr).T, axis=0)

  def GetMeanHarmonicTonnetz(self, y, sr):
    r'''
    Compute mean Tonnetz on the harmonic component.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean Tonnetz vector computed on harmonic component.

    References:
      - Tonnetz features: Harte et al. (2006). See Librosa tonnetz docs.
      - Librosa tonnetz: https://librosa.org/doc/latest/api/generated/librosa.feature.tonnetz.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean Tonnetz on the harmonic component.
      instance = AudiosHelper()

      result = instance.GetMeanHarmonicTonnetz(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    # Extract harmonic component.
    harmonic = self.GetHarmonicEffect(y)
    # Compute and return Tonnetz mean on harmonic component.
    # Return result.
    return self.GetMeanTonnetz(harmonic, sr=sr)

  def GetMeanTonnetz(self, y, sr):
    r'''
    Compute mean Tonnetz features across time.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean Tonnetz vector across frames.

    References:
      - Tonnetz: Harte et al. (2006) and Librosa documentation.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean Tonnetz features across time.
      instance = AudiosHelper()

      result = instance.GetMeanTonnetz(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute and return mean tonnetz across frames.
    # Return result.
    return np.mean(librosa.feature.tonnetz(y=y, sr=sr).T, axis=0)

  def GetMeanRMS(self, y, sr):
    r'''
    Compute mean root-mean-square energy across frames.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean RMS energy per frame.

    References:
      - RMS energy and librosa RMS: https://librosa.org/doc/latest/api/generated/librosa.feature.rms.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean root-mean-square energy across frames.
      instance = AudiosHelper()

      result = instance.GetMeanRMS(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute and return mean RMS across frames.
    # Return result.
    return np.mean(librosa.feature.rms(y=y).T, axis=0)

  def GetMeanSpectralCentroid(self, y, sr):
    r'''
    Compute mean spectral centroid across frames.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean spectral centroid per frame.

    References:
      - Spectral centroid and bandwidth: Klapuri & Davy (2007). See Librosa docs.
      - Librosa spectral_centroid: https://librosa.org/doc/latest/api/generated/librosa.feature.spectral_centroid.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean spectral centroid across frames.
      instance = AudiosHelper()

      result = instance.GetMeanSpectralCentroid(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute and return mean spectral centroid across frames.
    # Return result.
    return np.mean(librosa.feature.spectral_centroid(y=y, sr=sr).T, axis=0)

  def GetMeanSpectralBandwidth(self, y, sr):
    r'''
    Compute mean spectral bandwidth across frames.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean spectral bandwidth per frame.

    References:
      - Spectral bandwidth discussion and Librosa docs.
      - Librosa spectral_bandwidth: https://librosa.org/doc/latest/api/generated/librosa.feature.spectral_bandwidth.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean spectral bandwidth across frames.
      instance = AudiosHelper()

      result = instance.GetMeanSpectralBandwidth(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute and return mean spectral bandwidth across frames.
    # Return result.
    return np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr).T, axis=0)

  def GetMeanSpectralRolloff(self, y, sr):
    r'''
    Compute mean spectral rolloff across frames.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean spectral rolloff per frame.

    References:
      - Spectral rolloff: Librosa documentation.
      - Librosa spectral_rolloff: https://librosa.org/doc/latest/api/generated/librosa.feature.spectral_rolloff.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean spectral rolloff across frames.
      instance = AudiosHelper()

      result = instance.GetMeanSpectralRolloff(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute and return mean spectral rolloff across frames.
    # Return result.
    return np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr).T, axis=0)

  def GetMeanSpectralFlatness(self, y, sr):
    r'''
    Compute mean spectral flatness across frames.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean spectral flatness per frame.

    References:
      - Spectral flatness literature and Librosa docs.
      - Dubnov et al. (2004) on spectral flatness.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean spectral flatness across frames.
      instance = AudiosHelper()

      result = instance.GetMeanSpectralFlatness(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute and return mean spectral flatness across frames.
    # Return result.
    return np.mean(librosa.feature.spectral_flatness(y=y).T, axis=0)

  def GetMeanZCR(self, y, sr):
    r'''
    Compute mean zero-crossing rate across frames.

    Parameters:
      y (numpy.ndarray): 1-D audio time series.
      sr (int): Sampling rate.

    Returns:
      numpy.ndarray: Mean zero-crossing rate per frame.

    References:
      - Zero-crossing Rate features and Librosa docs.
      - Librosa zero_crossing_rate: https://librosa.org/doc/latest/api/generated/librosa.feature.zero_crossing_rate.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute mean zero-crossing rate across frames.
      instance = AudiosHelper()

      result = instance.GetMeanZCR(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute and return mean zero-crossing rate across frames.
    # Return result.
    return np.mean(librosa.feature.zero_crossing_rate(y=y).T, axis=0)

  def GenerateScaledMelSpectrogram(self, y, sr, hopLength=512, nFFT=2048, numMels=128):
    r'''
    Create a log-scaled Mel spectrogram (dB) suitable for visualization or model input.

    Parameters:
      y (numpy.ndarray): Audio time series.
      sr (int): Sampling rate.
      hopLength (int): Hop length for STFT.
      nFFT (int): FFT size.
      numMels (int): Number of Mel bands to generate.

    Returns:
      numpy.ndarray: Mel spectrogram in decibels (shape: n_mels x frames).

    References:
      - Mel spectrogram and power_to_db: Librosa documentation.
      - Librosa melspectrogram: https://librosa.org/doc/latest/api/generated/librosa.feature.melspectrogram.html
      - Librosa power_to_db: https://librosa.org/doc/latest/api/generated/librosa.power_to_db.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Create a log-scaled Mel spectrogram (dB) suitable for visualization or model input.
      instance = AudiosHelper()

      result = instance.GenerateScaledMelSpectrogram(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa.feature

    # Compute mel spectrogram using librosa.
    mel = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hopLength, n_fft=nFFT, n_mels=numMels)
    # Convert the mel spectrogram to magnitude.
    spectrogram = np.abs(mel)
    # Convert power spectrogram to decibel units.
    melDB = librosa.power_to_db(spectrogram, ref=np.max)
    # Return the decibel mel spectrogram.
    # Return result.
    return melDB

  def GenerateSTFT(self, y, sr, hopLength=512, nFFT=2048):
    r'''
    Compute a log-amplitude STFT spectrogram.

    Parameters:
      y (numpy.ndarray): Audio time series.
      sr (int): Sampling rate.
      hopLength (int): Hop length for STFT.
      nFFT (int): FFT size.

    Returns:
      numpy.ndarray: Log-amplitude STFT spectrogram.

    References:
      - STFT and amplitude-to-db: Librosa documentation.
      - Librosa amplitude_to_db: https://librosa.org/doc/latest/api/generated/librosa.amplitude_to_db.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute a log-amplitude STFT spectrogram.
      instance = AudiosHelper()

      result = instance.GenerateSTFT(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    import librosa

    # Compute STFT using librosa.
    stft = librosa.core.stft(y, hop_length=hopLength, n_fft=nFFT)
    # Compute magnitude spectrogram from complex STFT.
    spectrogram = np.abs(stft)
    # Convert amplitude spectrogram to decibels.
    logSpectro = librosa.amplitude_to_db(spectrogram)
    # Return the log-amplitude spectrogram.
    # Return result.
    return logSpectro

  def GetBFCC(self, y, sr=16000):
    r'''
    Compute BFCC (bark-frequency cepstral coefficients) using spafe.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate (fs) forwarded to spafe.bfcc.

    Returns:
      numpy.ndarray: BFCC feature matrix.

    References:
      - BFCC paper: https://asmp-eurasipjournals.springeropen.com/track/pdf/10.1186/s13636-017-0100-x

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute BFCC (bark-frequency cepstral coefficients) using spafe.
      instance = AudiosHelper()

      result = instance.GetBFCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.bfcc import bfcc

    # Compute and return BFCC features via spafe.
    # Return result.
    return bfcc(y, fs=sr, normalize=0)

  def GetGFCC(self, y, sr=16000):
    r'''
    Compute GFCC (gammatone-frequency cepstral coefficients) using spafe.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: GFCC feature matrix.

    References:
      - GFCC reference: https://www.researchgate.net/publication/309149564_Robust_Speaker_Verification_Using_GFCC_Based_i-Vectors

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute GFCC (gammatone-frequency cepstral coefficients) using spafe.
      instance = AudiosHelper()

      result = instance.GetGFCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.gfcc import gfcc

    # Compute and return GFCC features via spafe.
    # Return result.
    return gfcc(y, fs=sr, normalize=0)

  def GetLFCC(self, y, sr=16000):
    r'''
    Compute LFCC (linear-frequency cepstral coefficients) using spafe.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: LFCC feature matrix.

    References:
      - LFCC reference: http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.63.8029&rep=rep1&type=pdf

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute LFCC (linear-frequency cepstral coefficients) using spafe.
      instance = AudiosHelper()

      result = instance.GetLFCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.lfcc import lfcc

    # Compute and return LFCC features via spafe.
    # Return result.
    return lfcc(y, fs=sr, normalize=0)

  def GetLPC(self, y, sr=16000):
    r'''
    Compute LPC coefficients using spafe.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: LPC coefficient matrix.

    References:
      - Linear predictive coding (LPC) literature and implementations.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute LPC coefficients using spafe.
      instance = AudiosHelper()

      result = instance.GetLPC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.lpc import lpc

    # Compute and return LPC coefficients via spafe.
    # Return result.
    return lpc(y, fs=sr)

  def GetLPCC(self, y, sr=16000):
    r'''
    Compute LPCC coefficients using spafe.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: LPCC coefficient matrix.

    References:
      - LPCC and LP-based cepstral literature.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute LPCC coefficients using spafe.
      instance = AudiosHelper()

      result = instance.GetLPCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.lpc import lpcc

    # Compute and return LPCC coefficients via spafe.
    # Return result.
    return lpcc(y, fs=sr, normalize=0)

  def GetMFCC(self, y, sr=16000):
    r'''
    Compute MFCC using spafe (not librosa's MFCC).

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: MFCC feature matrix from spafe.

    References:
      - MFCC literature and implementations. See Milner & Shao (2006) and Librosa docs.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute MFCC using spafe (not librosa's MFCC).
      instance = AudiosHelper()

      result = instance.GetMFCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.mfcc import mfcc

    # Compute and return MFCC via spafe.
    # Return result.
    return mfcc(y, fs=sr, normalize=0)

  def GetIMFCC(self, y, sr=16000):
    r'''
    Compute IMFCC (inverse MFCC) using spafe.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: IMFCC feature matrix.

    References:
      - IMFCC reference literature and spafe implementation.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute IMFCC (inverse MFCC) using spafe.
      instance = AudiosHelper()

      result = instance.GetIMFCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.mfcc import imfcc

    # Compute and return IMFCC features via spafe.
    # Return result.
    return imfcc(y, fs=sr, normalize=0)

  def GetMSRCC(self, y, sr=16000):
    r'''
    Compute MSRCC features using spafe.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: MSRCC feature matrix.

    References:
      - MSRCC reference: http://www.apsipa.org/proceedings/2018/pdfs/0001945.pdf

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute MSRCC features using spafe.
      instance = AudiosHelper()

      result = instance.GetMSRCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.msrcc import msrcc

    # Compute and return MSRCC features via spafe.
    # Return result.
    return msrcc(y, fs=sr, normalize=0)

  def GetNGCC(self, y, sr=16000):
    r'''
    Compute NGCC features using spafe.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: NGCC feature matrix.

    References:
      - NGCC references and related publications.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute NGCC features using spafe.
      instance = AudiosHelper()

      result = instance.GetNGCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.ngcc import ngcc

    # Compute and return NGCC features via spafe.
    # Return result.
    return ngcc(y, fs=sr, normalize=0)

  def GetPNCC(self, y, sr=16000):
    r'''
    Compute PNCC features using spafe.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: PNCC feature matrix.

    References:
      - PNCC implementation reference: https://github.com/supikiti/PNCC/blob/master/pncc.py

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute PNCC features using spafe.
      instance = AudiosHelper()

      result = instance.GetPNCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.pncc import pncc

    # Compute and return PNCC features via spafe.
    # Return result.
    return pncc(y, fs=sr, normalize=0)

  def GetPSRCC(self, y, sr=16000):
    r'''
    Compute PSRCC features using spafe.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: PSRCC feature matrix.

    References:
      - PSRCC reference: http://www.apsipa.org/proceedings/2018/pdfs/0001945.pdf

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute PSRCC features using spafe.
      instance = AudiosHelper()

      result = instance.GetPSRCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.psrcc import psrcc

    # Compute and return PSRCC features via spafe.
    # Return result.
    return psrcc(y, fs=sr, normalize=0)

  def GetPLP(self, y, sr):
    r'''
    Compute PLP features using spafe.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: PLP feature matrix.

    References:
      - PLP literature and spafe usage notes.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute PLP features using spafe.
      instance = AudiosHelper()

      result = instance.GetPLP(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    from spafe.features.rplp import plp

    # Compute and return PLP features via spafe.
    # Return result.
    return plp(y, fs=sr, normalize=0)

  def GetRPLP(self, y, sr):
    r'''
    Compute RPLP features using spafe.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: RPLP feature matrix.

    References:
      - RPLP references and spafe implementation.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute RPLP features using spafe.
      instance = AudiosHelper()

      result = instance.GetRPLP(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    from spafe.features.rplp import rplp

    # Compute and return RPLP features via spafe.
    # Return result.
    return rplp(y, fs=sr, normalize=0)

  def GetMeanBFCC(self, y, sr=16000):
    r'''
    Return mean BFCC coefficients across time (per-coefficient mean).

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean BFCC vector.

    References:
      - BFCC paper: https://asmp-eurasipjournals.springeropen.com/track/pdf/10.1186/s13636-017-0100-x

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean BFCC coefficients across time (per-coefficient mean).
      instance = AudiosHelper()

      result = instance.GetMeanBFCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.bfcc import bfcc

    # Compute BFCC and return per-coefficient mean.
    # Return result.
    return np.mean(bfcc(y, fs=sr, normalize=0), axis=0)

  def GetMeanGFCC(self, y, sr=16000):
    r'''
    Return mean GFCC coefficients across time.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean GFCC vector.

    References:
      - GFCC reference: https://www.researchgate.net/publication/309149564_Robust_Speaker_Verification_Using_GFCC_Based_i-Vectors

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean GFCC coefficients across time.
      instance = AudiosHelper()

      result = instance.GetMeanGFCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.gfcc import gfcc

    # Compute GFCC and return per-coefficient mean.
    # Return result.
    return np.mean(gfcc(y, fs=sr, normalize=0), axis=0)

  def GetMeanLFCC(self, y, sr=16000):
    r'''
    Return mean LFCC coefficients across time.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean LFCC vector.

    References:
      - LFCC reference: http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.63.8029&rep=rep1&type=pdf

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean LFCC coefficients across time.
      instance = AudiosHelper()

      result = instance.GetMeanLFCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.lfcc import lfcc

    # Compute LFCC and return per-coefficient mean.
    # Return result.
    return np.mean(lfcc(y, fs=sr, normalize=0), axis=0)

  def GetMeanLPC(self, y, sr=16000):
    r'''
    Return mean LPC coefficients across time.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean LPC vector.

    References:
      - LPC refernece: https://superkogito.github.io/spafe/features/lpc.html

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean LPC coefficients across time.
      instance = AudiosHelper()

      result = instance.GetMeanLPC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.lpc import lpc

    # Compute LPC and return per-coefficient mean.
    # Return result.
    return np.mean(lpc(y, fs=sr)[0], axis=0)

  def GetMeanLPCC(self, y, sr=16000):
    r'''
    Return mean LPCC coefficients across time.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean LPCC vector.

    References:
      - LPCC literature on cepstral analysis.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean LPCC coefficients across time.
      instance = AudiosHelper()

      result = instance.GetMeanLPCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.lpc import lpcc

    # Compute LPCC and return per-coefficient mean.
    # Return result.
    return np.mean(lpcc(y, fs=sr, normalize=0), axis=0)

  def GetMeanMFCC(self, y, sr=16000):
    r'''
    Return mean MFCC coefficients (from spafe-mfcc) across time.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean MFCC vector.

    References:
      - MFCC reference: https://spafe.readthedocs.io/en/latest/features/mfcc.html
      - Milner & Shao (2006) reference for MFCC reconstruction.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean MFCC coefficients (from spafe-mfcc) across time.
      instance = AudiosHelper()

      result = instance.GetMeanMFCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.mfcc import mfcc

    # Compute MFCC via spafe and return per-coefficient mean.
    # Return result.
    return np.mean(mfcc(y, fs=sr, normalize=0), axis=0)

  def GetMeanIMFCC(self, y, sr=16000):
    r'''
    Return mean IMFCC coefficients across time.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean IMFCC vector.

    References:
      - IMFCC literature and spafe docs.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean IMFCC coefficients across time.
      instance = AudiosHelper()

      result = instance.GetMeanIMFCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.mfcc import imfcc

    # Compute IMFCC via spafe and return per-coefficient mean.
    # Return result.
    return np.mean(imfcc(y, fs=sr, normalize=0), axis=0)

  def GetMeanMSRCC(self, y, sr=16000):
    r'''
    Return mean MSRCC coefficients across time.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean MSRCC vector.

    References:
      - MSRCC reference: http://www.apsipa.org/proceedings/2018/pdfs/0001945.pdf

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean MSRCC coefficients across time.
      instance = AudiosHelper()

      result = instance.GetMeanMSRCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.msrcc import msrcc

    # Compute MSRCC via spafe and return per-coefficient mean.
    # Return result.
    return np.mean(msrcc(y, fs=sr, normalize=0), axis=0)

  def GetMeanNGCC(self, y, sr=16000):
    r'''
    Return mean NGCC coefficients across time.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean NGCC vector.

    References:
      - NGCC references in the literature.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean NGCC coefficients across time.
      instance = AudiosHelper()

      result = instance.GetMeanNGCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.ngcc import ngcc

    # Compute NGCC via spafe and return per-coefficient mean.
    # Return result.
    return np.mean(ngcc(y, fs=sr, normalize=0), axis=0)

  def GetMeanPNCC(self, y, sr=16000):
    r'''
    Return mean PNCC coefficients across time.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean PNCC vector.

    References:
      - PNCC implementation: https://github.com/supikiti/PNCC/blob/master/pncc.py

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean PNCC coefficients across time.
      instance = AudiosHelper()

      result = instance.GetMeanPNCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.pncc import pncc

    # Compute PNCC via spafe and return per-coefficient mean.
    # Return result.
    return np.mean(pncc(y, fs=sr, normalize=0), axis=0)

  def GetMeanPSRCC(self, y, sr=16000):
    r'''
    Return mean PSRCC coefficients across time.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean PSRCC vector.

    References:
      - PSRCC reference: http://www.apsipa.org/proceedings/2018/pdfs/0001945.pdf

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean PSRCC coefficients across time.
      instance = AudiosHelper()

      result = instance.GetMeanPSRCC(y=np.zeros((4, 4)))
      print(result)

    '''

    from spafe.features.psrcc import psrcc

    # Compute PSRCC via spafe and return per-coefficient mean.
    # Return result.
    return np.mean(psrcc(y, fs=sr, normalize=0), axis=0)

  def GetMeanPLP(self, y, sr):
    r'''
    Return mean PLP coefficients across time.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean PLP vector.

    References:
      - PLP literature.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean PLP coefficients across time.
      instance = AudiosHelper()

      result = instance.GetMeanPLP(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    from spafe.features.rplp import plp

    # Compute PLP via spafe and return per-coefficient mean.
    # Return result.
    return np.mean(plp(y, fs=sr, normalize=0), axis=0)

  def GetMeanRPLP(self, y, sr):
    r'''
    Return mean RPLP coefficients across time.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      numpy.ndarray: Mean RPLP vector.

    References:
      - RPLP and rasta-PLP references.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Return mean RPLP coefficients across time.
      instance = AudiosHelper()

      result = instance.GetMeanRPLP(
      y=np.zeros((4, 4)),
      sr=16000,
      )
      print(result)

    '''

    from spafe.features.rplp import rplp

    # Compute RPLP via spafe and return per-coefficient mean.
    # Return result.
    return np.mean(rplp(y, fs=sr, normalize=0), axis=0)

  def GetAllMeanAudioFeatures(self, y, sr=16000):
    r'''
    Compute all mean audio features available in this class.

    Parameters:
      y (numpy.ndarray): Signal.
      sr (int): Sample rate.

    Returns:
      dict: Dictionary with mean feature vectors for all available features.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Compute all mean audio features available in this class.
      instance = AudiosHelper()

      result = instance.GetAllMeanAudioFeatures(y=np.zeros((4, 4)))
      print(result)

    '''

    d = {
      "MeanHTKMFCC"          : self.GetMeanHtkMFCC(y, sr),
      "MeanChroma"           : self.GetMeanChroma(y, sr),
      "MeanChromaSTFT"       : self.GetMeanChromaSTFT(y, sr),
      "MeanChromaCqt"        : self.GetMeanChromaCqt(y, sr),
      "MeanChromaCens"       : self.GetMeanChromaCens(y, sr),
      "MeanMelSpectrogram"   : self.GetMeanMelSpectrogram(y, sr),
      "MeanSpectralContrast" : self.GetMeanSpectralContrast(y, sr),
      "MeanHarmonicTonnetz"  : self.GetMeanHarmonicTonnetz(y, sr),
      "MeanTonnetz"          : self.GetMeanTonnetz(y, sr),
      "MeanRMS"              : self.GetMeanRMS(y, sr),
      "MeanSpectralCentroid" : self.GetMeanSpectralCentroid(y, sr),
      "MeanSpectralBandwidth": self.GetMeanSpectralBandwidth(y, sr),
      "MeanSpectralRolloff"  : self.GetMeanSpectralRolloff(y, sr),
      "MeanSpectralFlatness" : self.GetMeanSpectralFlatness(y, sr),
      "MeanZCR"              : self.GetMeanZCR(y, sr),
      "MeanBFCC"             : self.GetMeanBFCC(y, sr),
      "MeanGFCC"             : self.GetMeanGFCC(y, sr),
      "MeanLFCC"             : self.GetMeanLFCC(y, sr),
      "MeanLPC"              : self.GetMeanLPC(y, sr),
      "MeanLPCC"             : self.GetMeanLPCC(y, sr),
      "MeanMFCC"             : self.GetMeanMFCC(y, sr),
      # "MeanIMFCC" : self.GetMeanIMFCC(y, sr),
      "MeanMSRCC"            : self.GetMeanMSRCC(y, sr),
      "MeanNGCC"             : self.GetMeanNGCC(y, sr),
      "MeanPNCC"             : self.GetMeanPNCC(y, sr),
      "MeanPSRCC"            : self.GetMeanPSRCC(y, sr),
      "MeanPLP"              : self.GetMeanPLP(y, sr),
      "MeanRPLP"             : self.GetMeanRPLP(y, sr),
    }
    return d  # Return the dictionary of all mean features.

  def ExtractAudioFeaturesViaParselmouth(self, voiceSample, f0Min, f0Max, unit):
    r'''
    Extract voice features (pitch, jitter, shimmer, HNR, MFCC means) using parselmouth (Praat bindings).

    Parameters:
      voiceSample (str or numpy.ndarray): Path to audio file or a compatible array accepted by parselmouth.Sound.
      f0Min (float): Minimum pitch (Hz) for pitch extraction.
      f0Max (float): Maximum pitch (Hz) for pitch extraction.
      unit (str): Unit used by Praat for mean/std extraction (e.g., 'Hertz').

    Returns:
      dict: Dictionary with keys for f0 mean/std, hnr, jitter/shimmer measures, duration and mfccMean coefficients.

    References:
      - Parselmouth (Praat bindings) documentation: https://parselmouth.readthedocs.io/en/stable/

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Extract voice features (pitch, jitter, shimmer, HNR, MFCC means) using parselmouth (Praat bindin...
      instance = AudiosHelper()

      result = instance.ExtractAudioFeaturesViaParselmouth(
      voiceSample=np.zeros((4, 4)),
      f0Min=0.5,
      f0Max=0.5,
      unit="example",
      )
      print(result)

    '''

    import parselmouth
    from parselmouth.praat import call

    # Create a parselmouth Sound object from the provided input.
    sound = parselmouth.Sound(voiceSample)

    # Convert the sound to a Praat pitch object using given bounds.
    pitch = call(sound, "To Pitch", 0.0, f0Min, f0Max)
    # Extract mean pitch using Praat call.
    f0Mean = call(pitch, "Get mean", 0, 0, unit)
    # Extract pitch standard deviation using Praat call.
    f0StdDeviation = call(pitch, "Get standard deviation", 0, 0, unit)

    # Estimate harmonicity (HNR) from the sound.
    harmonicity = call(sound, "To Harmonicity (cc)", 0.01, f0Min, 0.1, 1.0)
    # Get mean harmonicity (HNR) value.
    hnr = call(harmonicity, "Get mean", 0, 0)

    # Convert sound to a point process for jitter/shimmer measures.
    pointProcess = call(sound, "To PointProcess (periodic, cc)", f0Min, f0Max)
    # Compute various jitter measures using Praat point process APIs.
    jitterRelative = call(pointProcess, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    jitterAbsolute = call(pointProcess, "Get jitter (local, absolute)", 0, 0, 0.0001, 0.02, 1.3)
    jitterRap = call(pointProcess, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3)
    jitterPpq5 = call(pointProcess, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3)
    jitterDDP = call(pointProcess, "Get jitter (ddp)", 0, 0, 0.0001, 0.02, 1.3)
    # Compute various shimmer measures using Praat APIs.
    shimmerRelative = call([sound, pointProcess], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    shimmerLocalDb = call([sound, pointProcess], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    shimmerApq3 = call([sound, pointProcess], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    shimmerApq5 = call([sound, pointProcess], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    # Get number of voiced points in the point process.
    numPoints = call(pointProcess, "Get number of points")
    # Get total duration of the sound.
    duration = call(sound, "Get total duration")

    # Extract MFCC coefficients using parselmouth Sound API.
    mfccObject = sound.to_mfcc(number_of_coefficients=12)
    # Convert the MFCC object to a numpy array.
    mfcc = mfccObject.to_array()
    # Compute mean MFCC coefficients across time.
    mfccMean = list(np.mean(mfcc.T, axis=0))

    # Build the result dictionary with extracted features.
    R = {
      "f0Mean"         : f0Mean,
      "f0StdDeviation" : f0StdDeviation,
      "hnr"            : hnr,
      "jitterRelative" : jitterRelative,
      "jitterAbsolute" : jitterAbsolute,
      "jitterRap"      : jitterRap,
      "jitterPpq5"     : jitterPpq5,
      "jitterDDP"      : jitterDDP,
      "shimmerRelative": shimmerRelative,
      "shimmerLocalDb" : shimmerLocalDb,
      "shimmerApq3"    : shimmerApq3,
      "shimmerApq5"    : shimmerApq5,
      "numPoints"      : numPoints,
      "duration"       : duration,
    }
    # Append mean MFCC coefficients to the result dictionary with numbered keys.
    for i, coef in enumerate(mfccMean):
      R["mfccMean" + str(i)] = coef

    # Return the assembled feature dictionary.
    # Return result.
    return R

  def SaveAudio(self, y, sr, filePath, format="wav"):
    r'''
    Write an audio waveform to a file.

    Float waveforms are automatically scaled to the 16-bit PCM range expected
    by ``soundfile``, and the parent directories of the destination are
    created when missing. This complements :func:`AudiosHelper.Load` with the
    missing write side of audio I/O.

    Parameters:
      y (numpy.ndarray): Waveform samples (float or int), mono or (channels, n).
      sr (int): Sample rate of the waveform.
      filePath (str or Path): Destination file path; the extension selects the format when format is None.
      format (str, Optional): Output format ("wav", "flac", "ogg"); default "wav".

    Returns:
      str: The path the audio was written to.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      audio = AudiosHelper()
      waveform = np.sin(np.linspace(0, 2 * np.pi, 16000))
      audio.SaveAudio(waveform, 16000, "out/sample.wav")

    '''

    # Import the writer lazily so the module imports without soundfile.
    import soundfile as sf

    # Normalize the path once.
    filePath = str(filePath)
    # Convert float waveforms to the int16 PCM convention.
    data = np.asarray(y)
    if (data.dtype.kind == "f"):
      peak = np.max(np.abs(data)) if (data.size) else 0.0
      if (peak > 0):
        data = data / peak * 0.99
      data = (data * 32767.0).astype(np.int16)
    # Create the destination directory when missing.
    os.makedirs(os.path.dirname(os.path.abspath(filePath)) or ".", exist_ok=True)
    # Write the samples with soundfile.
    sf.write(filePath, data, int(sr), format=format.upper())
    return filePath

  def PlotWaveform(self, y, sr=16000, outputPath=None, dpi=720, title="Waveform"):
    r'''
    Plot (and optionally save) the waveform of an audio signal.

    Time on the x-axis is derived from the sample rate. When ``outputPath``
    is given the figure is saved in both PNG and PDF formats; otherwise it is
    returned as a matplotlib figure without saving.

    Parameters:
      y (numpy.ndarray): Waveform samples.
      sr (int, Optional): Sample rate for the time axis. Default is 16000.
      outputPath (str or Path, Optional): When given, the figure is saved there (PNG + PDF).
      dpi (int, Optional): Output resolution when saving. Default is 720.
      title (str, Optional): Figure title. Default is "Waveform".

    Returns:
      matplotlib.figure.Figure: The generated figure (closed after saving when outputPath is given).

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      audio = AudiosHelper()
      y = np.sin(np.linspace(0, 2 * np.pi, 16000))
      audio.PlotWaveform(y, sr=22050, outputPath="figs/waveform.png")

    '''

    # Import matplotlib lazily to keep module import light.
    import matplotlib.pyplot as plt

    # Build the time axis from the sample rate.
    samples = np.asarray(y)
    time = np.arange(samples.shape[-1]) / float(sr)
    # Draw the waveform.
    figure, axis = plt.subplots(figsize=(10, 3))
    axis.plot(time, samples, lw=0.5, color="#377eb8")
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Amplitude")
    axis.set_title(title)
    figure.tight_layout()
    # Save when a destination is requested.
    if (outputPath is not None):
      from pathlib import Path as _Path
      outputPath = _Path(outputPath)
      outputPath.parent.mkdir(parents=True, exist_ok=True)
      figure.savefig(outputPath.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
      figure.savefig(outputPath.with_suffix(".pdf"), dpi=dpi, bbox_inches="tight")
      plt.close(figure)
      return figure
    return figure

  def ResampleAudio(self, y, originalSr, targetSr):
    r'''
    Resample a waveform to a target sample rate.

    A thin wrapper over librosa's resampler that validates the rates and
    preserves dtype where possible. Resampling is the standard first step
    when mixing recordings from different devices.

    Parameters:
      y (numpy.ndarray): Waveform samples.
      originalSr (int): Sample rate of the input waveform.
      targetSr (int): Desired output sample rate.

    Returns:
      numpy.ndarray: The resampled waveform.

    Raises:
      ValueError: If either sample rate is not positive.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      audio = AudiosHelper()
      y = np.sin(np.linspace(0, 2 * np.pi, 16000))
      resampled = audio.ResampleAudio(y, 48000, 16000)
      print(resampled.shape)

    '''

    # Import librosa lazily (optional dependency).
    import librosa

    # Both rates must be positive.
    if (originalSr <= 0 or targetSr <= 0):
      raise ValueError(f"Sample rates must be positive, got {originalSr} and {targetSr}")
    # No-op when the rates already match.
    if (int(originalSr) == int(targetSr)):
      return np.asarray(y)
    # Delegate to librosa's polyphase resampler.
    return librosa.resample(np.asarray(y), orig_sr=int(originalSr), target_sr=int(targetSr))

  def CalculateAudioSNR(self, signal, noise):
    r'''
    Compute the signal-to-noise ratio (SNR) in decibels between a signal and its noise.

    The SNR is ``10 * log10(P_signal / P_noise)`` using mean-square power.
    Either operand can be a full waveform or a precomputed noise track;
    arrays of different lengths are aligned from the start to the shorter one.

    Parameters:
      signal (numpy.ndarray): The clean signal samples.
      noise (numpy.ndarray): The noise samples (same length or shorter).

    Returns:
      float: SNR in dB; ``inf`` when the noise is silent, ``-inf`` when the signal is silent.

    Raises:
      ValueError: If either input is empty.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      audio = AudiosHelper()
      clean = np.sin(np.linspace(0, 2 * np.pi, 16000))
      noisy = clean + 0.01
      snr = audio.CalculateAudioSNR(clean, clean - noisy)
      print(snr)

    '''

    # Validate the inputs.
    signalArray = np.asarray(signal, dtype=float)
    noiseArray = np.asarray(noise, dtype=float)
    if (signalArray.size == 0 or noiseArray.size == 0):
      raise ValueError("Signal and noise must both be non-empty")
    # Align lengths from the start.
    length = min(signalArray.size, noiseArray.size)
    signalArray = signalArray[:length]
    noiseArray = noiseArray[:length]
    # Mean-square powers.
    signalPower = float(np.mean(signalArray ** 2))
    noisePower = float(np.mean(noiseArray ** 2))
    # Silent noise means infinite SNR; silent signal means minus infinity.
    if (noisePower == 0):
      return float("inf")
    if (signalPower == 0):
      return float("-inf")
    return float(10.0 * np.log10(signalPower / noisePower))

  def GetMelImage(self, y, sr=16000, numMels=128, hopLength=512, nFFT=2048, outFrames=128, axisLast=True):
    r'''
    Generate a Mel spectrogram image (2D numpy array) from audio time series.

    Parameters:
      y (numpy.ndarray): Audio time series.
      sr (int): Sampling rate.
      numMels (int): Number of Mel bands.
      hopLength (int): Hop length for STFT.
      nFFT (int): FFT size.
      outFrames (int): Desired number of output frames (time dimension).

    Returns:
      numpy.ndarray: Mel spectrogram image with shape (numMels, outFrames, 3) if axisLast is True, else (3, numMels, outFrames).

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.AudioHelper import AudiosHelper

      # Generate a Mel spectrogram image (2D numpy array) from audio time series.
      instance = AudiosHelper()

      result = instance.GetMelImage(y=np.zeros((4, 4)))
      print(result)

    '''

    import librosa.feature

    # Generate Mel spectrogram in dB.
    melDB = self.GenerateScaledMelSpectrogram(y, sr, hopLength, nFFT, numMels)

    if (melDB.shape[1] < outFrames):
      # Pad with zeros if there are fewer frames than outFrames.
      padWidth = outFrames - melDB.shape[1]
      melDB = np.pad(melDB, ((0, 0), (0, padWidth)), mode="constant", constant_values=(melDB.min(),))
    elif (melDB.shape[1] > outFrames):
      # Truncate to outFrames if there are more frames.
      melDB = melDB[:, :outFrames]

    delta = librosa.feature.delta(melDB)
    delta2 = librosa.feature.delta(melDB, order=2)
    # Stack the Mel spectrogram and its deltas to create a 3-channel image.
    melImage = np.stack([melDB, delta, delta2], axis=-1)

    # Normalize the image to zero mean and unit variance.
    melImage = (melImage - np.mean(melImage)) / np.std(melImage)

    # Return the Mel spectrogram image.
    return melImage


def SplitAudio(audioPath, method="silence", minSilence=0.4, minSegment=0.5, topDb=30):
  r'''
  Silence-based segmentation of an audio file.

  Parameters:
    audioPath (str): Path to the audio file.
    method (str, optional): Only ``"silence"`` is supported. Default is
    ``"silence"``.
    minSilence (float, optional): Shortest gap (seconds) that ends a
    segment. Default is 0.4.
    minSegment (float, optional): Shortest kept segment (seconds). Default
    is 0.5.
    topDb (int, optional): Librosa ``top_db`` threshold. Default is 30.

  Returns:
    dict: ``{"segments": [{"start", "end", "duration"}], "sampleRate",
    "duration"}``.

  Raises:
    ValueError: When the file cannot be read or librosa is unavailable.

  Examples
  --------
  .. code-block:: python

    from HMB.AudioHelper import SplitAudio

    # Silence-based segmentation of an audio file.
    result = SplitAudio(audioPath="path/to/input")
    print(result)

  '''
  try:
    import librosa
  except ImportError:
    raise ValueError("SplitAudio requires librosa (pip install hmb-helpers[audio]).")
  if (method != "silence"):
    raise ValueError(f"SplitAudio method {method!r} is not supported (use 'silence').")
  if (not audioPath or not os.path.isfile(audioPath)):
    raise ValueError(f"SplitAudio could not read {audioPath!r}.")
  waveform, sampleRate = librosa.load(audioPath, sr=None, mono=True)
  nonMuted = librosa.effects.split(waveform, top_db=topDb)
  duration = len(waveform) / sampleRate
  segments = []
  for start, end in nonMuted:
    startT, endT = start / sampleRate, end / sampleRate
    if (endT - startT >= minSegment):
      segments.append({"start": round(startT, 3), "end": round(endT, 3), "duration": round(endT - startT, 3)})
  return {"segments": segments, "sampleRate": sampleRate, "duration": round(duration, 3)}


def ComputeSpectrogram(audioPath, nFFT=2048, hopLength=512, kind="mel"):
  r'''
  Mel or linear spectrogram arrays for an audio file.

  Parameters:
    audioPath (str): Path to the audio file.
    nFFT (int, optional): FFT window size. Default is 2048.
    hopLength (int, optional): Hop size in samples. Default is 512.
    kind (str, optional): ``"mel"`` or ``"linear"``. Default is ``"mel"``.

  Returns:
    dict: ``{"spectrogram": ndarray, "shape", "kind", "sampleRate"}``.

  Raises:
    ValueError: When the file cannot be read or librosa is unavailable.

  Examples
  --------
  .. code-block:: python

    from HMB.AudioHelper import ComputeSpectrogram
    ComputeSpectrogram("missing.wav")

  '''
  try:
    import librosa
  except ImportError:
    raise ValueError("ComputeSpectrogram requires librosa (pip install hmb-helpers[audio]).")
  if (kind not in ("mel", "linear")):
    raise ValueError(f"ComputeSpectrogram kind {kind!r} is not supported.")
  if (not audioPath or not os.path.isfile(audioPath)):
    raise ValueError(f"ComputeSpectrogram could not read {audioPath!r}.")
  waveform, sampleRate = librosa.load(audioPath, sr=None, mono=True)
  if (kind == "mel"):
    spec = librosa.feature.melspectrogram(y=waveform, sr=sampleRate, n_fft=nFFT, hop_length=hopLength)
  else:
    spec = np.abs(librosa.stft(waveform, n_fft=nFFT, hop_length=hopLength))
  return {"spectrogram": spec, "shape": spec.shape, "kind": kind, "sampleRate": sampleRate}


def AudioFileInfo(audioPath):
  r'''
  Duration, channels, and sample rate of an audio file.

  Parameters:
    audioPath (str): Path to the audio file.

  Returns:
    dict: ``{"duration", "channels", "sampleRate", "frames"}``.

  Raises:
    ValueError: When the file cannot be read (WAV via the wave module; other formats need librosa).

  Examples
  --------
  .. code-block:: python

    from HMB.AudioHelper import AudioFileInfo

    # Duration, channels, and sample rate of an audio file.
    result = AudioFileInfo(audioPath="path/to/input")
    print(result)

  '''
  import wave
  if (audioPath.lower().endswith(".wav")):
    with wave.open(str(audioPath), "rb") as handle:
      frames = handle.getnframes()
      sampleRate = handle.getframerate()
      channels = handle.getnchannels()
    return {
      "duration"  : round(frames / sampleRate, 3),
      "channels"  : channels,
      "sampleRate": sampleRate,
      "frames"    : frames,
    }
  try:
    import librosa
  except ImportError:
    raise ValueError("AudioFileInfo needs librosa for non-WAV files (pip install hmb-helpers[audio]).")
  waveform, sampleRate = librosa.load(audioPath, sr=None, mono=False)
  channels = 1 if (waveform.ndim == 1) else waveform.shape[0]
  return {"duration": round(waveform.shape[-1] / sampleRate, 3), "channels": channels, "sampleRate": sampleRate,
          "frames"  : int(waveform.shape[-1])}
