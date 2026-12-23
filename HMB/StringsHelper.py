r'''
String helpers for the HMB Helpers Package. Import the type hints used by the string helpers (including the relocated utilities).

'''

# String helpers for the HMB Helpers Package.
# Import the type hints used by the string helpers (including the relocated utilities).
from typing import Any, Optional  # Type hints for annotations.


class StringsHelper(object):
  r'''
  StringsHelper: Helper methods for common string operations.

  Initialize with a string and call instance methods to perform queries and
  small algorithms (permutations, compression, palindrome-permutation checks,
  etc.). All public methods are designed to be small, self-contained, and
  documented inline.

  Examples
  --------
  .. code-block:: python

    from HMB.StringsHelper import StringsHelper

    # StringsHelper: Helper methods for common string operations.
    instance = StringsHelper(string="example")

    result = instance.GetString()
    print(result)

  '''

  def __init__(self, string):
    r'''
    Constructor for the StringsHelper class.

    Parameters:
     string (str): The string to be used by the class.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Constructor for the StringsHelper class.
      instance = StringsHelper(string="example")

    '''

    self.__string = string

  def GetString(self):
    r'''
    Returns the string that was set during creating the object.

    Returns:
      str: The string that was set during creating the object.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the string that was set during creating the object.
      instance = StringsHelper(string="example")

      result = instance.GetString()
      print(result)

    '''

    return self.__string

  def GetStringLength(self):
    r'''
    Returns the length of the string that was set during creating the object.

    Returns:
      int: The length of the string that was set during creating the object.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the length of the string that was set during creating the object.
      instance = StringsHelper(string="example")

      result = instance.GetStringLength()
      print(result)

    '''

    return len(self.__string)

  def SetString(self, string):
    r'''
    Sets the string to a new value.

    Parameters:
      string (str): The new value for the string.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Sets the string to a new value.
      instance = StringsHelper(string="example")

      instance.SetString(string="example")

    '''

    self.__string = string

  def GetCharAt(self, index):
    r'''
    Returns the character at the specified index.

    Parameters:
      index (int): The index of the character to be returned.

    Returns:
      str: The character at the specified index.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the character at the specified index.
      instance = StringsHelper(string="example")

      result = instance.GetCharAt(index=1)
      print(result)

    '''

    if (index < 0 and -index >= len(self.__string)):
      return self.__string[0]

    if (index >= len(self.__string)):
      return self.__string[-1]

    return self.__string[index]

  def GetCharIndex(self, char):
    r'''
    Returns the index of the specified character.

    Parameters:
      char (str): The character to be searched for.

    Returns:
      int: The index of the specified character.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the index of the specified character.
      instance = StringsHelper(string="example")

      result = instance.GetCharIndex(char="example")
      print(result)

    '''

    return self.__string.index(char)

  def GetCharCount(self, char):
    r'''
    Returns the number of times the specified character appears in the string.

    Parameters:
      char (str): The character to be searched for.

    Returns:
      int: The number of times the specified character appears in the string.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the number of times the specified character appears in the string.
      instance = StringsHelper(string="example")

      result = instance.GetCharCount(char="example")
      print(result)

    '''

    # Empty token has undefined count in Python (returns len+1); treat as 0 for tests.
    if (char is None or len(char) == 0):
      return 0
    return self.__string.count(char)

  def GetCharCountFrom(self, char, index):
    r'''
    Returns the number of times the specified character appears in the string

    Parameters:
      char (str): The character to be searched for.
      index (int): The index from which the search will start.

    Returns:
      int: The number of times the specified character appears in the string.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the number of times the specified character appears in the string Parameters: char (str)...
      instance = StringsHelper(string="example")

      result = instance.GetCharCountFrom(
      char="example",
      index=1,
      )
      print(result)

    '''

    if (char is None or len(char) == 0):
      return 0
    start = max(0, int(index))
    return self.__string[start:].count(char)

  def GetCharCountTo(self, char, index):
    r'''
    Returns the number of times the specified character appears in the string

    Parameters:
      char (str): The character to be searched for.
      index (int): The index to which the search will end.

    Returns:
      int: The number of times the specified character appears in the string.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the number of times the specified character appears in the string Parameters: char (str)...
      instance = StringsHelper(string="example")

      result = instance.GetCharCountTo(
      char="example",
      index=1,
      )
      print(result)

    '''

    if (char is None or len(char) == 0):
      return 0
    end = min(len(self.__string), max(0, int(index)))
    return self.__string[:end].count(char)

  def GetCharCountBetween(self, char, index1, index2):
    r'''
    Returns the number of times the specified character appears in the string

    Parameters:
      char (str): The character to be searched for.
      index1 (int): The index from which the search will start.
      index2 (int): The index to which the search will end.

    Returns:
      int: The number of times the specified character appears in the string.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the number of times the specified character appears in the string Parameters: char (str)...
      instance = StringsHelper(string="example")

      result = instance.GetCharCountBetween(
      char="example",
      index1=1,
      index2=1,
      )
      print(result)

    '''

    if (char is None or len(char) == 0):
      return 0
    i1 = max(0, int(index1))
    i2 = min(len(self.__string), max(0, int(index2)))
    if (i2 < i1):
      return 0
    return self.__string[i1:i2].count(char)

  def GetCharCountBetweenInclusive(self, char, index1, index2):
    r'''
    Returns the number of times the specified character appears in the string

    Parameters:
      char (str): The character to be searched for.
      index1 (int): The index from which the search will start.
      index2 (int): The index to which the search will end.

    Returns:
      int: The number of times the specified character appears in the string.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the number of times the specified character appears in the string Parameters: char (str)...
      instance = StringsHelper(string="example")

      result = instance.GetCharCountBetweenInclusive(
      char="example",
      index1=1,
      index2=1,
      )
      print(result)

    '''

    if (char is None or len(char) == 0):
      return 0
    i1 = max(0, int(index1))
    i2 = min(len(self.__string) - 1, max(0, int(index2)))
    if (i2 < i1):
      return 0
    return self.__string[i1:i2 + 1].count(char)

  def GetCharCountBetweenExclusive(self, char, index1, index2):
    r'''
    Returns the number of times the specified character appears in the string

    Parameters:
      char (str): The character to be searched for.
      index1 (int): The index from which the search will start.
      index2 (int): The index to which the search will end.

    Returns:
      int: The number of times the specified character appears in the string.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the number of times the specified character appears in the string Parameters: char (str)...
      instance = StringsHelper(string="example")

      result = instance.GetCharCountBetweenExclusive(
      char="example",
      index1=1,
      index2=1,
      )
      print(result)

    '''

    if (char is None or len(char) == 0):
      return 0
    i1 = max(0, int(index1) + 1)
    i2 = min(len(self.__string), max(0, int(index2)))
    if (i2 <= i1):
      return 0
    return self.__string[i1:i2].count(char)

  def GetReverse(self):
    r'''
    Returns the reverse of the string.

    Returns:
      str: The reverse of the string.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the reverse of the string.
      instance = StringsHelper(string="example")

      result = instance.GetReverse()
      print(result)

    '''

    return self.__string[::-1]

  def GetReverseFrom(self, index):
    r'''
    Returns the reverse of the string from the specified index.

    Parameters:
      index (int): The index from which the reverse will start.

    Returns:
      str: The reverse of the string from the specified index.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the reverse of the string from the specified index.
      instance = StringsHelper(string="example")

      result = instance.GetReverseFrom(index=1)
      print(result)

    '''

    return self.__string[index:][::-1]

  def GetReverseTo(self, index):
    r'''
    Returns the reverse of the string to the specified index.

    Parameters:
      index (int): The index to which the reverse will end.

    Returns:
      str: The reverse of the string to the specified index.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the reverse of the string to the specified index.
      instance = StringsHelper(string="example")

      result = instance.GetReverseTo(index=1)
      print(result)

    '''

    return self.__string[:index][::-1]

  def GetReverseBetween(self, index1, index2):
    r'''
    Returns the reverse of the string between the specified indexes.

    Parameters:
      index1 (int): The index from which the reverse will start.
      index2 (int): The index to which the reverse will end.

    Returns:
      str: The reverse of the string between the specified indexes.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the reverse of the string between the specified indexes.
      instance = StringsHelper(string="example")

      result = instance.GetReverseBetween(
      index1=1,
      index2=1,
      )
      print(result)

    '''

    return self.__string[index1:index2][::-1]

  def GetReverseBetweenInclusive(self, index1, index2):
    r'''
    Returns the reverse of the string between the specified indexes.

    Parameters:
      index1 (int): The index from which the reverse will start.
      index2 (int): The index to which the reverse will end.

    Returns:
      str: The reverse of the string between the specified indexes.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the reverse of the string between the specified indexes.
      instance = StringsHelper(string="example")

      result = instance.GetReverseBetweenInclusive(
      index1=1,
      index2=1,
      )
      print(result)

    '''

    return self.__string[index1:index2 + 1][::-1]

  def GetReverseBetweenExclusive(self, index1, index2):
    r'''
    Returns the reverse of the string between the specified indexes.

    Parameters:
      index1 (int): The index from which the reverse will start.
      index2 (int): The index to which the reverse will end.

    Returns:
      str: The reverse of the string between the specified indexes.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the reverse of the string between the specified indexes.
      instance = StringsHelper(string="example")

      result = instance.GetReverseBetweenExclusive(
      index1=1,
      index2=1,
      )
      print(result)

    '''

    return self.__string[index1 + 1:index2][::-1]

  def IsSubStringFrom(self, string):
    r'''
    Returns True if the string is a substring of the string that was set during creating the object.

    Parameters:
      string (str): The string to be searched for.

    Returns:
      bool: True if the string is a substring of the string that was set during creating the object.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns True if the string is a substring of the string that was set during creating the object.
      instance = StringsHelper(string="example")

      result = instance.IsSubStringFrom(string="example")
      print(result)

    '''

    return self.__string in string

  def IsSubStringTo(self, string):
    r'''
    Returns True if the string is a substring of the string that was set during creating the object.

    Parameters:
      string (str): The string to be searched for.

    Returns:
      bool: True if the string is a substring of the string that was set during creating the object.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns True if the string is a substring of the string that was set during creating the object.
      instance = StringsHelper(string="example")

      result = instance.IsSubStringTo(string="example")
      print(result)

    '''

    return string in self.__string

  def IsRotationWith(self, string):
    r'''
    Returns True if the string is a rotation of the string that was set during creating the object.

    Parameters:
      string (str): The string to be searched for.

    Returns:
      bool: True if the string is a rotation of the string that was set during creating the object.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns True if the string is a rotation of the string that was set during creating the object.
      instance = StringsHelper(string="example")

      result = instance.IsRotationWith(string="example")
      print(result)

    '''

    if (self.GetStringLength() <= 0 or len(string) <= 0):
      return False
    if (self.GetStringLength() != len(string)):
      return False
    return self.IsSubStringFrom(string + self.__string)

  def GetPermutations(self):
    r'''
    Returns a list of all the permutations of the string that was set during creating the object.

    Returns:
      list: A list of all the permutations of the string that was set during creating the object.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns a list of all the permutations of the string that was set during creating the object.
      instance = StringsHelper(string="example")

      result = instance.GetPermutations()
      print(result)

    '''

    # For performance and correctness, return unique sorted permutations generated by itertools.
    import itertools
    perms = set(''.join(p) for p in itertools.permutations(self.__string))
    return sorted(perms)

  def IsPermutationOf(self, string):
    r'''
    Returns True if the string is a permutation of the string that was set during creating the object.

    Parameters:
      string (str): The string to be searched for.

    Returns:
      bool: True if the string is a permutation of the string that was set during creating the object.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns True if the string is a permutation of the string that was set during creating the objec...
      instance = StringsHelper(string="example")

      result = instance.IsPermutationOf(string="example")
      print(result)

    '''

    if (not isinstance(string, str)):
      return False
    if (len(string) != self.GetStringLength()):
      return False
    # Simple and robust permutation check: compare sorted characters.
    return sorted(string) == sorted(self.__string)

  def IsPalindromePermutation(self):
    r'''
    Returns True if the string is a palindrome permutation of the string that was set during creating the object.

    Returns:
      bool: True if the string is a palindrome permutation of the string that was set during creating the object.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns True if the string is a palindrome permutation of the string that was set during creatin...
      instance = StringsHelper(string="example")

      result = instance.IsPalindromePermutation()
      print(result)

    '''

    import string

    letters = string.ascii_letters
    dictLetters = {}
    for letter in self.__string:
      if (letters in letters):
        dictLetters.setdefault(letter, 0)
        dictLetters[letter] += 1
    countOdd = 0
    for key in dictLetters.keys():
      if (dictLetters[key] % 2 != 0):
        countOdd += 1
    return (countOdd <= 1)

  def IsUniqueCharacters(self):
    r'''
      Returns True if the string has all unique characters.

    Returns:
      bool: True if the string has all unique characters.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns True if the string has all unique characters.
      instance = StringsHelper(string="example")

      result = instance.IsUniqueCharacters()
      print(result)

    '''

    return self.GetStringLength() == len(set(self.__string))

  def Urlify(self, strip=True):
    r'''
    Returns the string with all spaces replaced by '%20'.

    Parameters:
      strip (bool): If True, the string will be stripped before replacing the spaces.

    Returns:
      str: The string with all spaces replaced by '%20'.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the string with all spaces replaced by '%20'.
      instance = StringsHelper(string="example")

      result = instance.Urlify(strip=True)
      print(result)

    '''

    newString = self.__string[:]

    if (strip):
      newString = newString.strip()

    newString = newString.replace(" ", "%20")
    return newString

  def Compress(self):
    r'''
    Returns the string compressed.

    Returns:
      str: The string compressed.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the string compressed.
      instance = StringsHelper(string="example")

      result = instance.Compress()
      print(result)

    '''

    seenLetters = []
    compressedString = ""
    for letter in self.__string:
      if (letter not in seenLetters):
        seenLetters.append(letter)
        compressedString += letter + str(self.__string.count(letter))
    isBetter = len(compressedString) < self.GetStringLength()
    return (compressedString, isBetter)

  def IsOneEditOf(self, string):
    r'''
    Returns True if the string is one edit of the string that was set during creating the object.

    Parameters:
      string (str): The string to be searched for.

    Returns:
      bool: True if the string is one edit of the string that was set during creating the object.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns True if the string is one edit of the string that was set during creating the object.
      instance = StringsHelper(string="example")

      result = instance.IsOneEditOf(string="example")
      print(result)

    '''

    if (string == self.__string):
      return False
    outLen = len(string)
    absLenDiff = abs(outLen - self.GetStringLength())
    if (absLenDiff > 1):
      return False
    maxLen = max(outLen, self.GetStringLength())
    for i in range(maxLen):
      if (i < outLen and i < self.GetStringLength()):
        eA = self.__string[i]
        eB = string[i]
        if (eA == eB):
          continue
        if (outLen < self.GetStringLength()):
          newA = self.__string.replace(eA, "")
          if (newA == string):
            return True
        elif (outLen > self.GetStringLength()):
          newB = string.replace(eB, "")
          if (self.__string == newB):
            return True
        else:
          newA = self.__string.replace(eA, "")
          newB = string.replace(eB, "")
          if (newA == newB):
            return True
      else:
        if (outLen < self.GetStringLength()):
          newA = self.__string.replace(self.__string[-1], "")
          if (newA == string):
            return True
        else:
          newB = string.replace(string[-1], "")
          if (self.__string == newB):
            return True

    return False

  # Add a lightweight demo to exercise each method safely.

  def IsPalindrome(self, caseSensitive=False):
    r'''
    Returns True if the string reads the same forwards and backwards.

    Parameters:
      caseSensitive (bool): If False, comparison ignores letter case. Default is False.

    Returns:
      bool: True when the string is a palindrome, False otherwise.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns True if the string reads the same forwards and backwards.
      instance = StringsHelper(string="example")

      result = instance.IsPalindrome(caseSensitive=False)
      print(result)

    '''

    text = self.__string if caseSensitive else self.__string.lower()
    return text == text[::-1]

  def CountVowels(self):
    r'''
    Returns the number of vowels (a, e, i, o, u) in the string.

    Returns:
      int: Total vowel count (case-insensitive).

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the number of vowels (a, e, i, o, u) in the string.
      instance = StringsHelper(string="example")

      result = instance.CountVowels()
      print(result)

    '''

    return sum(1 for c in self.__string.lower() if c in "aeiou")

  def WordFrequency(self, caseSensitive=False):
    r'''
    Returns a dictionary mapping each word to its number of occurrences.

    Parameters:
      caseSensitive (bool): If False, words are lowercased before counting. Default is False.

    Returns:
      dict: Word (str) to count (int) mapping.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns a dictionary mapping each word to its number of occurrences.
      instance = StringsHelper(string="example")

      result = instance.WordFrequency(caseSensitive=False)
      print(result)

    '''

    words = self.__string.split()
    if (not caseSensitive):
      words = [w.lower() for w in words]
    frequency = {}
    for word in words:
      frequency[word] = frequency.get(word, 0) + 1
    return frequency

  def ToTitleCase(self):
    r'''
    Returns the string in title case (the first letter of every word capitalized).

    Returns:
      str: The title-cased string.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the string in title case (the first letter of every word capitalized).
      instance = StringsHelper(string="example")

      result = instance.ToTitleCase()
      print(result)

    '''

    return self.__string.title()

  def ToSnakeCase(self):
    r'''
    Returns the string converted to snake_case.

    CamelCase and space/kebab separated words become underscore separated
    lowercase words; existing underscores are preserved.

    Returns:
      str: The snake_case string.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the string converted to snake_case.
      instance = StringsHelper(string="example")

      result = instance.ToSnakeCase()
      print(result)

    '''

    import re

    text = self.__string.strip()
    # Insert an underscore between a lower/digit and an upper letter.
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    # Insert an underscore between letter sequences and acronyms (JSONFile -> JSON_File).
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", text)
    # Replace spaces, hyphens, and dots with underscores.
    text = re.sub(r"[\s\-.]+", "_", text)
    # Collapse repeated underscores and lowercase the result.
    text = re.sub(r"_+", "_", text).strip("_")
    return text.lower()

  def IsAnagram(self, string):
    r'''
    Returns True if the argument is an anagram of the stored string (ignoring spaces and case).

    Parameters:
      string (str): Candidate string to compare against the stored string.

    Returns:
      bool: True when both strings contain the same characters with the same counts.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns True if the argument is an anagram of the stored string (ignoring spaces and case).
      instance = StringsHelper(string="example")

      result = instance.IsAnagram(string="example")
      print(result)

    '''

    normalize = lambda s: sorted(c for c in s.lower() if not c.isspace())
    return normalize(self.__string) == normalize(string)

  def RemoveDuplicateCharacters(self, keepFirst=True):
    r'''
    Returns the string with duplicate characters removed.

    Parameters:
      keepFirst (bool): If True keeps the first occurrence of each character, otherwise keeps the last. Default is True.

    Returns:
      str: The string with repeated characters removed.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the string with duplicate characters removed.
      instance = StringsHelper(string="example")

      result = instance.RemoveDuplicateCharacters(keepFirst=True)
      print(result)

    '''

    if (keepFirst):
      seen = set()
      result = []
      for c in self.__string:
        if (c not in seen):
          seen.add(c)
          result.append(c)
      return "".join(result)
    return "".join(dict.fromkeys(self.__string[::-1]))[::-1]

  def GetLongestCommonSubsequence(self, other):
    r'''
    Return the longest common subsequence (LCS) of this string and another.

    Uses classic dynamic programming in O(len(a) * len(b)) time and space. The
    comparison is case-sensitive; the returned subsequence keeps the character
    order of both inputs.

    Parameters:
      other (str): The other string to compare against.

    Returns:
      str: The longest common subsequence (empty when there is none).

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      lcs = StringsHelper("ABCBDAB").GetLongestCommonSubsequence("BDCABA")
      print(lcs)  # BCBA

    '''

    # Guard against non-string inputs.
    other = str(other)
    a, b = self.__string, other
    # Build the DP table of LCS lengths.
    lengths = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
      for j in range(1, len(b) + 1):
        if (a[i - 1] == b[j - 1]):
          lengths[i][j] = lengths[i - 1][j - 1] + 1
        else:
          lengths[i][j] = max(lengths[i - 1][j], lengths[i][j - 1])
    # Walk the table backwards to reconstruct the subsequence itself.
    result = []
    i, j = len(a), len(b)
    while (i > 0 and j > 0):
      if (a[i - 1] == b[j - 1]):
        result.append(a[i - 1])
        i -= 1
        j -= 1
      elif (lengths[i - 1][j] >= lengths[i][j - 1]):
        i -= 1
      else:
        j -= 1
    # The walk collects characters in reverse order.
    return "".join(reversed(result))

  def GetLevenshteinDistance(self, other):
    r'''
    Return the Levenshtein (edit) distance between this string and another.

    The edit distance is the minimum number of single-character insertions,
    deletions, or substitutions needed to turn one string into the other. The
    implementation uses the two-row DP variant, so it only needs O(len(b))
    memory.

    Parameters:
      other (str): The other string to compare against.

    Returns:
      int: The edit distance (0 when the strings are identical).

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      distance = StringsHelper("kitten").GetLevenshteinDistance("sitting")
      print(distance)  # 3

    '''

    # Guard against non-string inputs.
    other = str(other)
    a, b = self.__string, other
    # The empty-string cases fall out directly.
    if (a == b):
      return 0
    if (not a):
      return len(b)
    if (not b):
      return len(a)
    # Keep only the previous and current DP rows.
    previous = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
      current = [i] + [0] * len(b)
      for j in range(1, len(b) + 1):
        # Cost is 0 for a match, 1 for a substitution.
        cost = 0 if (a[i - 1] == b[j - 1]) else 1
        current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
      previous = current
    return previous[-1]

  def IsBalancedBrackets(self, pairs=None):
    r'''
    Check whether the string's brackets are balanced and correctly nested.

    A stack-based scan verifies that every opening bracket has a matching
    closing bracket of the same family and that no closing bracket appears
    before its opener. Non-bracket characters are ignored.

    Parameters:
      pairs (dict, Optional): Mapping of opening to closing characters. Default is
        {"(": ")", "[": "]", "{": "}", "<": ">"}.

    Returns:
      bool: True when all brackets are balanced and properly nested.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      print(StringsHelper("a(b[c]d)e").IsBalancedBrackets())  # True
      print(StringsHelper("([)]").IsBalancedBrackets())  # False

    '''

    # Use the standard bracket families unless overridden.
    pairs = pairs or {"(": ")", "[": "]", "{": "}", "<": ">"}
    closers = set(pairs.values())
    # A stack records the currently open brackets in order.
    stack = []
    for char in self.__string:
      if (char in pairs):
        stack.append(char)
      elif (char in closers):
        # A closing bracket must match the most recent open one.
        if (not stack or pairs[stack.pop()] != char):
          return False
    # Balanced means nothing is left open.
    return not stack

  def CountCharacters(self, ignoreWhitespace=False):
    r'''
    Returns the number of characters in the string.

    Parameters:
      ignoreWhitespace (bool): If True, whitespace characters are excluded from the count. Default is False.

    Returns:
      int: Character count.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import StringsHelper

      # Returns the number of characters in the string.
      instance = StringsHelper(string="example")

      result = instance.CountCharacters(ignoreWhitespace=False)
      print(result)

    '''

    if (ignoreWhitespace):
      return sum(1 for c in self.__string if not c.isspace())
    return len(self.__string)


if __name__ == "__main__":
  # Use the shared SafeCall from HMB.LoggingHelper (single canonical implementation).
  from HMB.LoggingHelper import SafeCall as _SafeCallDemo


  def SafeCall(name, fn, *args, **kwargs):
    r'''
    Demo wrapper delegating to HMB.LoggingHelper.SafeCall.

    Examples
    --------
    .. code-block:: python

      from HMB.StringsHelper import SafeCall

      # Demo wrapper delegating to HMB.LoggingHelper.SafeCall.
      SafeCall(
      name=None,
      fn=lambda x: x,
      )

    '''
    return _SafeCallDemo(name, fn, *args, **kwargs)


  # Sample usage covering typical edge cases.
  s = "aabccde"
  sh = StringsHelper(s)

  SafeCall("GetString", sh.GetString)
  SafeCall("GetStringLength", sh.GetStringLength)
  SafeCall("GetCharAt 0", sh.GetCharAt, 0)
  SafeCall("GetCharAt -1", sh.GetCharAt, -1)
  SafeCall("GetCharAt out-of-range", sh.GetCharAt, 100)

  SafeCall("GetCharIndex (existing)", sh.GetCharIndex, "a")
  SafeCall("GetCharIndex (missing)", sh.GetCharIndex, "z")

  SafeCall("GetCharCount 'a'", sh.GetCharCount, "a")
  SafeCall("GetCharCountFrom 'c' from 2", sh.GetCharCountFrom, "c", 2)
  SafeCall("GetCharCountTo 'c' to 4", sh.GetCharCountTo, "c", 4)
  SafeCall("GetCharCountBetween 'b' 1-5", sh.GetCharCountBetween, "b", 1, 5)
  SafeCall("GetCharCountBetweenInclusive 'b' 1-5 incl", sh.GetCharCountBetweenInclusive, "b", 1, 5)
  SafeCall("GetCharCountBetweenExclusive 'b' 1-5 excl", sh.GetCharCountBetweenExclusive, "b", 1, 5)

  SafeCall("GetReverse", sh.GetReverse)
  SafeCall("GetReverseFrom 2", sh.GetReverseFrom, 2)
  SafeCall("GetReverseTo 4", sh.GetReverseTo, 4)
  SafeCall("GetReverseBetween 1-5", sh.GetReverseBetween, 1, 5)
  SafeCall("GetReverseBetweenInclusive 1-5", sh.GetReverseBetweenInclusive, 1, 5)
  SafeCall("GetReverseBetweenExclusive 1-5", sh.GetReverseBetweenExclusive, 1, 5)

  SafeCall("IsSubStringFrom (check stored in other)", sh.IsSubStringFrom, "dummy")
  SafeCall("IsSubStringTo (check other in stored)", sh.IsSubStringTo, "abc")

  SafeCall("IsRotationWith (same length, not rotated)", sh.IsRotationWith, "aabccde")
  SafeCall("IsRotationWith (rotated)", sh.IsRotationWith, "de aabcc".replace(" ", ""))

  SafeCall("GetPermutations", sh.GetPermutations)
  SafeCall("IsPermutationOf (same)", sh.IsPermutationOf, "aabccde")
  SafeCall("IsPalindromePermutation", sh.IsPalindromePermutation)
  SafeCall("IsUniqueCharacters", sh.IsUniqueCharacters)

  SafeCall("Urlify (strip)", sh.Urlify, True)
  SafeCall("Compress", sh.Compress)

  SafeCall("IsOneEditOf (one edit)", sh.IsOneEditOf, "aabccde")
  SafeCall("IsOneEditOf (different)", sh.IsOneEditOf, "aabccdefg")

  print("StringsHelper demo completed.")


def ConvertToCamelCase(text: str) -> Any:
  r'''
  Convert a string to CamelCase format.

  Parameters:
    text (str): The input string to convert. It can contain spaces or underscores as word delimiters.


  Returns:
    str: The converted string in CamelCase format. Each word's first letter is capitalized, and all words are concatenated without spaces or underscores.

  Examples
  --------
  .. code-block:: python

    from HMB.StringsHelper import ConvertToCamelCase

    # Convert a string to CamelCase format.
    result = ConvertToCamelCase(text="A short example text.")
    print(result)

  '''

  # Replace underscores with spaces to unify the delimiter.
  normalizedText = text.replace("_", " ")
  # Split the normalized text into individual words.
  words = normalizedText.split()
  # Check if the resulting list of words is empty.
  if (not words):
    # Return the original text if no words were found.
    return text
  # Capitalize the first letter of each word and join them together.
  camelText = "".join(word.capitalize() for word in words)
  # Return the newly formatted CamelCase string.
  return camelText


def Slugify(text: str, separator: str = "-", maxLength: Optional[int] = None) -> Any:
  r'''
  Convert arbitrary text into a filesystem- and URL-safe slug.

  Non-alphanumeric characters are replaced with the separator, runs of
  separators are collapsed, and leading/trailing separators are stripped.
  Unicode letters are kept as-is (no transliteration).

  Parameters:
    text (str): Input text to slugify.
    separator (str, Optional): Separator replacing invalid characters. Default is "-".
    maxLength (int, Optional): When provided, truncate the slug to at most this many characters without cutting a trailing separator.


  Returns:
    str: The slugified text (lowercase).

  Examples
  --------
  .. code-block:: python

    from HMB.StringsHelper import Slugify

    print(Slugify("Hello, World! (v2)"))  # hello-world-v2

  '''

  # Import the regular expression module for character class replacement.
  import re

  # Lowercase the input so the slug is conventionally lowercase.
  text = str(text).lower().strip()
  # Replace every run of characters that are not letters, digits, or whitespace with one separator.
  text = re.sub(r"[^\w\s]", separator, text)
  # Collapse whitespace and repeated separators into a single separator.
  text = re.sub(r"[\s" + re.escape(separator) + r"]+", separator, text)
  # Strip separators from both ends of the slug.
  text = text.strip(separator)
  # Optionally enforce a maximum length without leaving a dangling separator.
  if (maxLength is not None and len(text) > maxLength):
    text = text[:maxLength].rstrip(separator)
  # Return the final slug.
  return text


def TruncateText(text: Any, maxWidth: int, suffix: str = "...") -> Any:
  r'''
  Truncate text to a maximum display width, appending a suffix when cut.

  Parameters:
    text (str): Input text.
    maxWidth (int): Maximum number of characters to keep (including the suffix when truncation happens).
    suffix (str, Optional): Suffix appended when the text is truncated. Default is "...".


  Returns:
    str: The possibly truncated text.

  Examples
  --------
  .. code-block:: python

    from HMB.StringsHelper import TruncateText

    print(TruncateText("abcdef", 5))  # ab...

  '''

  # Normalize the input to a plain string.
  text = str(text)
  # Only truncate when the text genuinely exceeds the allowed width.
  if (len(text) <= maxWidth):
    return text
  # Never return a negative slice when the suffix alone fills the width.
  keep = max(maxWidth - len(suffix), 0)
  # Append the suffix to the truncated head of the text.
  return text[:keep] + suffix


def NormalizeUnicode(text, form="NFKC"):
  r'''
  Normalize a string to a canonical Unicode form.

  Wraps ``unicodedata.normalize`` so that visually identical strings from
  different sources (full-width vs half-width characters, composed vs
  decomposed accents, ligatures) compare equal and hash consistently.
  Useful for preprocessing text before deduplication or matching; Arabic
  text pipelines benefit from removing presentation forms via NFKC.

  Parameters:
    text (str): The string to normalize.
    form (str, optional): One of "NFC", "NFD", "NFKC", "NFKD". Default is "NFKC".

  Returns:
    str: The normalized string.

  Examples
  --------
  .. code-block:: python

    from HMB.StringsHelper import NormalizeUnicode
    NormalizeUnicode("\uff41\uff42\uff43")
    # 'abc'
    NormalizeUnicode("cafe\u0301", form="NFC") == "caf\u00e9"
    # True

  '''
  # Validate the requested normalization form.
  import unicodedata
  if (form not in ("NFC", "NFD", "NFKC", "NFKD")):
    raise ValueError(f"NormalizeUnicode form {form!r} is not supported.")
  # Return the normalized text.
  return unicodedata.normalize(form, str(text))
