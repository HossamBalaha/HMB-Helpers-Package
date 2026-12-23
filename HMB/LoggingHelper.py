r'''
Helper module of the HMB Helpers Package covering logging helper.

'''

# Import the logging library for the Logger class.
import logging  # Logging library for logging messages.
# Import the operating system interface for log directory creation.
import os  # Standard library for file and directory operations.
# Import the type hints used by the console helpers.
from typing import Any, Callable  # Type hints for annotations.


def SafeCall(name: Any, fn: Callable, *args, **kwargs) -> Any:
  r'''
  Safely call a function and print its result or any exceptions. It also prints a separator line for clarity.

  Parameters:
    name (str): Name of the function being called (for reporting).
    fn (Callable): The function to call.
    *args: Positional arguments to pass to the function.
    **kwargs: Keyword arguments to pass to the function.


  Returns:
    The result of the function call if successful, or None if an exception occurred.

  Examples
  --------
  .. code-block:: python

    from HMB.LoggingHelper import SafeCall

    # Safely call a function and print its result or any exceptions.
    result = SafeCall(
      name=None,
      fn=lambda x: x,
    )
    print(result)

  '''

  # Attempt to execute the target function with provided arguments.
  try:
    res = fn(*args, **kwargs)
    # Print the function name and its returned result.
    print(f"{name} ->", res)
    # Print a visual separator line.
    print("-" * 40)
    # Return the computed result to the caller.
    return res
    # Catch any runtime exceptions during function execution.
  except Exception as e:
    # Print the function name and exception details.
    print(f"{name} raised {type(e).__name__}:", e)
    # Print a visual separator line.
    print("-" * 40)
    # Return None to indicate failure.
    return None


# Module-level verbosity for the package's console output (see SetVerbosity).
_verbosityLevel: int = 1


def SetVerbosity(level: int) -> int:
  r'''
  Set the package-wide console verbosity used by :func:`fprint`.

  Levels:
    0 (silent): fprint output is suppressed.
    1 (normal): fprint prints with flush=True (the default, identical to
    the historical behavior of this package).
    2 (debug): identical to 1 today; reserved for extra diagnostics.

  Parameters:
    level (int): Verbosity level in {0, 1, 2}. Values outside the range are clamped.


  Returns:
    int: The verbosity level that is now in effect.

  Examples
  --------
  .. code-block:: python

    from HMB.LoggingHelper import SetVerbosity
    SetVerbosity(0)  # Silence package console output.
    SetVerbosity(1)  # Restore the default behavior.

  '''

  # Import the module state through the global namespace.
  global _verbosityLevel
  # Clamp the requested level into the supported range.
  _verbosityLevel = max(0, min(int(level), 2))
  # Return the effective level for caller feedback.
  return _verbosityLevel


def GetVerbosity() -> int:
  r'''
  Return the current package-wide console verbosity level.


  Returns:
    int: The verbosity level in effect (0 = silent, 1 = normal, 2 = debug).

  Examples
  --------
  .. code-block:: python

    from HMB.LoggingHelper import GetVerbosity

    # Return the current package-wide console verbosity level.
    result = GetVerbosity()
    print(result)

  '''

  # Expose the module state read-only.
  return _verbosityLevel


def fprint(msg: Any, *args, **kwargs) -> None:
  r'''
  Print a message with flush=True to ensure it appears immediately in the console.

  The message is suppressed when the package verbosity (see :func:`SetVerbosity`)
  is 0. The default verbosity of 1 keeps the historical behavior exactly.

  Parameters:
    msg (str): The message to print.
    *args: Additional positional arguments to pass to the print function.
    **kwargs: Additional keyword arguments to pass to the print function.


  Examples
  --------
  .. code-block:: python

    from HMB.LoggingHelper import fprint

    # Print a message with flush=True to ensure it appears immediately in the console.
    fprint(msg=None)

  '''

  # Honor the package verbosity: level 0 silences all package output.
  if (_verbosityLevel == 0):
    return
  # Delegate to print with flushing so long jobs stream their progress.
  print(msg, flush=True, *args, **kwargs)


class Logger():
  r'''
  A custom logger class that wraps around Python's built-in logging module.
  It provides additional features such as optional console printing, file logging, and custom log level icons.
  The Logger class allows you to easily log messages at different levels
  (info, warning, error, critical, success, question) with optional formatting and output destinations.

  Examples
  --------
  .. code-block:: python

    from HMB.LoggingHelper import Logger

    # A custom logger class that wraps around Python's built-in logging module.
    instance = Logger(name="example")

    instance.setupFileHandler()

  '''

  def __init__(
    self,
    name=__name__,
    format=None,
    doPrint=True,
    saveLogToFile=False,
    logFilePath=None
  ):
    r'''
    Initialize the Logger class.
    It configures the logging settings and creates a logger instance.

    Parameters:
      name (str): The name of the logger. Default is the module's __name__.
      format (str, Optional): The logging format string. If None, a default format is used. The default format includes the timestamp, log level, and message.
      doPrint (bool): Whether to also print the message to the console.
      saveLogToFile (bool): Whether to save the log messages to a file.
      logFilePath (str, Optional): The path to the log file. If None, a default path is used.

    Examples
    --------
    .. code-block:: python

      from HMB.LoggingHelper import Logger

      # Create a logger instance with default settings.
      logger = Logger(
        name="MyLogger",
        format="%(asctime)s - %(levelname)s - %(message)s",
        doPrint=True,
        saveLogToFile=True,
        logFilePath="logs/my_log.log"
      )

      # Log messages at different levels.
      logger.info("This is an informational message.")
      logger.warning("This is a warning message.")
      logger.error("This is an error message.")
      logger.critical("This is a critical error message.")
      logger.success("This is a success message.")
      logger.question("This is a question message.")
      logger.log("info", "Custom log message with default level.")

    '''

    # Assign the name parameter to the instance variable.
    self.name = name
    # Assign the doPrint parameter to the instance variable.
    self.doPrint = doPrint
    # Assign the saveLogToFile parameter to the instance variable.
    self.saveLogToFile = saveLogToFile
    # Assign the logFilePath parameter to the instance variable.
    self.logFilePath = logFilePath

    # Check if the format parameter is None.
    if (format is None):
      # Assign the default log format string.
      format = "%(asctime)s - %(levelname)s - %(message)s"

    # Configure only this instance's named logger; a dedicated console handler.
    # keeps the application's root logging configuration untouched.
    if (self.name is not None):
      # Create the logger instance with the specified name.
      self.logger = logging.getLogger(self.name)
    else:
      # Create the logger instance.
      self.logger = logging.getLogger(__name__)
    # Emit records from this logger directly at the INFO level.
    self.logger.setLevel(logging.INFO)
    # Avoid stacking duplicate handlers when the same name is constructed twice.
    if (not self.logger.handlers):
      # Route records through a private console handler with the chosen format.
      consoleHandler = logging.StreamHandler()
      # Attach the chosen format string to the console handler.
      consoleHandler.setFormatter(logging.Formatter(format))
      # Register the console handler on this logger only.
      self.logger.addHandler(consoleHandler)
      # Stop double emission through the application root logger's handlers.
      self.logger.propagate = False

    # Check if logging to a file is enabled.
    if (self.saveLogToFile):
      # Call the method to set up the file handler.
      self.setupFileHandler()

    # Define the alert system status icon.
    self.alertIcon = "\u26A0\uFE0F "
    # Define the information system status icon.
    self.infoIcon = "\u2139\uFE0F "
    # Define the success system status icon.
    self.successIcon = "\u2705 "
    # Define the error system status icon.
    self.errorIcon = "\u274C "
    # Define the critical system status icon.
    self.criticalIcon = "\u203C\uFE0F "
    # Define the question system status icon.
    self.questionIcon = "\u2753 "

  def setupFileHandler(self):
    r'''
    Set up the file handler for logging to a file.
    This method checks if the log file path is specified, creates the necessary directories if they do not exist,
    and adds a file handler to the logger.

    Examples
    --------
    .. code-block:: python

      from HMB.LoggingHelper import Logger

      # Set up the file handler for logging to a file.
      instance = Logger(name="example")

      instance.setupFileHandler()

    '''

    # Check if the log file path is None.
    if (self.logFilePath is None):
      # Assign a default log file path.
      self.logFilePath = "Default.log"

    # Extract the directory path from the log file path.
    logDir = os.path.dirname(self.logFilePath)
    # Create the log directory when missing (exist_ok guards the check/create race).
    if (logDir):
      os.makedirs(logDir, exist_ok=True)

    # Create a file handler instance.
    fileHandler = logging.FileHandler(self.logFilePath)
    # Create a formatter for the file handler.
    fileFormatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    # Set the formatter for the file handler.
    fileHandler.setFormatter(fileFormatter)
    # Add the file handler to the logger.
    self.logger.addHandler(fileHandler)

  def info(self, msg):
    r'''
    Log an informational message.

    Parameters:
      msg (str): The message to log.

    Examples
    --------
    .. code-block:: python

      from HMB.LoggingHelper import Logger

      # Log an informational message.
      instance = Logger(name="example")

      instance.info(msg="example")

    '''

    # Log the message at the info level.
    self.logger.info(msg)

    # Check if printing to the console is enabled.
    if (self.doPrint):
      # Format the message with the info icon.
      formattedMsgWithIcon = f"{self.infoIcon} {msg}"
      # Print the formatted message to the console.
      fprint(formattedMsgWithIcon)

  def warning(self, msg):
    r'''
    Log a warning message.

    Parameters:
      msg (str): The message to log.

    Examples
    --------
    .. code-block:: python

      from HMB.LoggingHelper import Logger

      # Log a warning message.
      instance = Logger(name="example")

      instance.warning(msg="example")

    '''

    # Log the message at the warning level.
    self.logger.warning(msg)

    # Check if printing to the console is enabled.
    if (self.doPrint):
      # Format the message with the alert icon.
      formattedMsgWithIcon = f"{self.alertIcon} {msg}"
      # Print the formatted message to the console.
      fprint(formattedMsgWithIcon)

  def error(self, msg):
    r'''
    Log an error message.

    Parameters:
      msg (str): The message to log.

    Examples
    --------
    .. code-block:: python

      from HMB.LoggingHelper import Logger

      # Log an error message.
      instance = Logger(name="example")

      instance.error(msg="example")

    '''

    # Log the message at the error level.
    self.logger.error(msg)

    # Check if printing to the console is enabled.
    if (self.doPrint):
      # Format the message with the error icon.
      formattedMsgWithIcon = f"{self.errorIcon} {msg}"
      # Print the formatted message to the console.
      fprint(formattedMsgWithIcon)

  def critical(self, msg):
    r'''
    Log a critical error message.

    Parameters:
      msg (str): The message to log.

    Examples
    --------
    .. code-block:: python

      from HMB.LoggingHelper import Logger

      # Log a critical error message.
      instance = Logger(name="example")

      instance.critical(msg="example")

    '''

    # Log the message at the critical level.
    self.logger.critical(msg)

    # Check if printing to the console is enabled.
    if (self.doPrint):
      # Format the message with the critical icon.
      formattedMsgWithIcon = f"{self.criticalIcon} {msg}"
      # Print the formatted message to the console.
      fprint(formattedMsgWithIcon)

  def success(self, msg):
    r'''
    Log a success message.

    Parameters:
      msg (str): The message to log.

    Examples
    --------
    .. code-block:: python

      from HMB.LoggingHelper import Logger

      # Log a success message.
      instance = Logger(name="example")

      instance.success(msg="example")

    '''

    # Log the message at the info level to represent success.
    self.logger.info(msg)

    # Check if printing to the console is enabled.
    if (self.doPrint):
      # Format the message with the success icon.
      formattedMsgWithIcon = f"{self.successIcon} {msg}"
      # Print the formatted message to the console.
      fprint(formattedMsgWithIcon)

  def question(self, msg):
    r'''
    Log a question message.

    Parameters:
      msg (str): The message to log.

    Examples
    --------
    .. code-block:: python

      from HMB.LoggingHelper import Logger

      # Log a question message.
      instance = Logger(name="example")

      instance.question(msg="example")

    '''

    # Log the message at the info level to represent a question.
    self.logger.info(msg)

    # Check if printing to the console is enabled.
    if (self.doPrint):
      # Format the message with the question icon.
      formattedMsgWithIcon = f"{self.questionIcon} {msg}"
      # Print the formatted message to the console.
      fprint(formattedMsgWithIcon)

  def log(self, level, msg):
    r'''
    Log a message at a specified level.

    Parameters:
      level (str): The logging level ("info", "warning", "error", "critical", "success", "question").
      msg (str): The message to log.

    Examples
    --------
    .. code-block:: python

      from HMB.LoggingHelper import Logger

      # Log a message at a specified level.
      instance = Logger(name="example")

      instance.log(
      level="example",
      msg="example",
      )

    '''

    # Convert the level string to lowercase for consistent comparison.
    level = level.lower()

    # Check if the level is info.
    if (level == "info"):
      # Call the info method.
      self.info(msg)
    # Check if the level is warning.
    elif (level == "warning"):
      # Call the warning method.
      self.warning(msg)
    # Check if the level is error.
    elif (level == "error"):
      # Call the error method.
      self.error(msg)
    # Check if the level is critical.
    elif (level == "critical"):
      # Call the critical method.
      self.critical(msg)
    # Check if the level is success.
    elif (level == "success"):
      # Call the success method.
      self.success(msg)
    # Check if the level is question.
    elif (level == "question"):
      # Call the question method.
      self.question(msg)
      # Handle any unrecognized logging level.
    else:
      # Log the message at the default info level.
      self.logger.info(msg)
      # Check if printing to the console is enabled.
      if (self.doPrint):
        # Print the message to the console.
        fprint(msg)
