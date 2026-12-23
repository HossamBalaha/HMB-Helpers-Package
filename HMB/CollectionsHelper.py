r'''
Helper module of the HMB Helpers Package covering collections helper.

'''

# Import the type hints used by the collections helpers.
from typing import Any  # Type hints for annotations.


def IsIterable(obj: Any) -> bool:
  r'''
  Check whether an object is iterable (strings and bytes included).

  Parameters:
    obj (object): Object to test.


  Returns:
    bool: True when iterating over the object is expected to work.

  Examples
  --------
  .. code-block:: python

    from HMB.CollectionsHelper import IsIterable

    print(IsIterable([1, 2]))  # True
    print(IsIterable(42))  # False

  '''

  # Try to obtain an iterator; any failure means the object is not iterable.
  try:
    iter(obj)
  except TypeError:
    return False
  # The object yielded an iterator, so it is iterable.
  return True


def ChunkIterable(iterable: Any, chunkSize: int) -> Any:
  r'''
  Yield successive fixed-size chunks from an iterable.

  The last chunk may be shorter than ``chunkSize``. Works with generators
  without materializing the whole sequence in memory.

  Parameters:
    iterable (iterable): Input sequence or generator.
    chunkSize (int): Positive number of items per chunk.

  Yields:
    list: The next chunk of items.


  Raises:
    ValueError: If ``chunkSize`` is not a positive integer.


  Examples
  --------
  .. code-block:: python

    from HMB.CollectionsHelper import ChunkIterable

    print(list(ChunkIterable([1, 2, 3, 4, 5], 2)))  # [[1, 2], [3, 4], [5]]

  '''

  # Validate the chunk size before touching the iterable.
  if (not isinstance(chunkSize, int) or chunkSize <= 0):
    raise ValueError("chunkSize must be a positive integer.")
  # Accumulate items until the chunk is full, then emit it.
  chunk = []
  for item in iterable:
    # Append the item to the current chunk.
    chunk.append(item)
    # Emit and reset once the chunk reached its target size.
    if (len(chunk) == chunkSize):
      yield chunk
      chunk = []
  # Emit any remaining partial chunk.
  if (chunk):
    yield chunk


def DeepMergeDicts(baseDict: Any, overrideDict: dict) -> Any:
  r'''
  Recursively merge two dictionaries, returning a new merged dictionary.

  Values from ``overrideDict`` win on conflicts except when both sides are
  dictionaries, in which case they are merged recursively. Neither input is
  modified.

  Parameters:
    baseDict (dict): Dictionary providing defaults.
    overrideDict (dict): Dictionary whose values take precedence.


  Returns:
    dict: A new dictionary containing the merged content.

  Examples
  --------
  .. code-block:: python

    from HMB.CollectionsHelper import DeepMergeDicts

    print(DeepMergeDicts({"a": {"x": 1}}, {"a": {"y": 2}}))  # {'a': {'x': 1, 'y': 2}}

  '''

  # Start from a shallow copy of the base dictionary.
  merged = dict(baseDict)
  # Fold every key of the override dictionary into the copy.
  for key, value in overrideDict.items():
    # Merge recursively when both sides hold mappings.
    if (key in merged and isinstance(merged[key], dict) and isinstance(value, dict)):
      merged[key] = DeepMergeDicts(merged[key], value)
    else:
      # Otherwise the override value simply wins.
      merged[key] = value
  # Return the freshly merged dictionary.
  return merged


def Flatten(iterable, depth=None):
  r'''
  Deep-flatten a nested iterable with optional depth control.

  Parameters:
    iterable (iterable): The nested structure (tuples/lists/sets/generators).
    depth (int, optional): Flatten at most this many levels; ``None`` means
    flatten fully. Default is ``None``.


  Returns:
    list: The flattened values in iteration order.

  Examples
  --------
  .. code-block:: python

    from HMB.CollectionsHelper import Flatten
    Flatten([1, [2, [3, [4]]]])
    # [1, 2, 3, 4]
    Flatten([1, [2, [3]]], depth=1)
    [1, 2, [3]]

  '''

  result = []

  def walk(item, currentDepth):
    r'''
    Run the walk step.

    Parameters:
      item (Any): Value supplied by the caller.
      currentDepth (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      # Run the walk step (called inside its enclosing scope).
      result = walk(item=None, currentDepth=None)
      print(result)

    '''
    if (
      (depth is not None and currentDepth > depth) or not hasattr(item, "__iter__") or isinstance(item, (str, bytes))):
      result.append(item)
      return
    for child in item:
      walk(child, currentDepth + 1)

  walk(iterable, 0)
  return result
