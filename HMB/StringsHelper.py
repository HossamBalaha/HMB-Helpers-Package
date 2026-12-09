class StringsHelper(object):
  r'''
  StringsHelper: Helper methods for common string operations.

  Initialize with a string and call instance methods to perform queries and
  small algorithms (permutations, compression, palindrome-permutation checks,
  etc.). All public methods are designed to be small, self-contained, and
  documented inline.
  '''

  def __init__(self, string):
    r'''
    Constructor for the StringsHelper class.

    Parameters:
     string (str): The string to be used by the class.
    '''

    self.__string = string

  def GetString(self):
    r'''
    Returns the string that was set during creating the object.

    Returns:
      str: The string that was set during creating the object.
    '''

    return self.__string

  def GetStringLength(self):
    r'''
    Returns the length of the string that was set during creating the object.

    Returns:
      int: The length of the string that was set during creating the object.
    '''

    return len(self.__string)

  def SetString(self, string):
    r'''
    Sets the string to a new value.

    Parameters:
      string (str): The new value for the string.
    Returns:
      None.
    '''

    self.__string = string

  def GetCharAt(self, index):
    r'''
    Returns the character at the specified index.

    Parameters:
      index (int): The index of the character to be returned.

    Returns:
      str: The character at the specified index.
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
    '''

    return self.__string.index(char)

  def GetCharCount(self, char):
    r'''
    Returns the number of times the specified character appears in the string.

    Parameters:
      char (str): The character to be searched for.

    Returns:
      int: The number of times the specified character appears in the string.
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
    '''

    return self.__string[::-1]

  def GetReverseFrom(self, index):
    r'''
    Returns the reverse of the string from the specified index.

    Parameters:
      index (int): The index from which the reverse will start.

    Returns:
      str: The reverse of the string from the specified index.
    '''

    return self.__string[index:][::-1]

  def GetReverseTo(self, index):
    r'''
    Returns the reverse of the string to the specified index.

    Parameters:
      index (int): The index to which the reverse will end.

    Returns:
      str: The reverse of the string to the specified index.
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
    '''

    return self.__string[index1 + 1:index2][::-1]

  def IsSubStringFrom(self, string):
    r'''
    Returns True if the string is a substring of the string that was set during creating the object.

    Parameters:
      string (str): The string to be searched for.

    Returns:
      bool: True if the string is a substring of the string that was set during creating the object.
    '''

    return self.__string in string

  def IsSubStringTo(self, string):
    r'''
    Returns True if the string is a substring of the string that was set during creating the object.

    Parameters:
      string (str): The string to be searched for.

    Returns:
      bool: True if the string is a substring of the string that was set during creating the object.
    '''

    return string in self.__string

  def IsRotationWith(self, string):
    r'''
    Returns True if the string is a rotation of the string that was set during creating the object.

    Parameters:
      string (str): The string to be searched for.

    Returns:
      bool: True if the string is a rotation of the string that was set during creating the object.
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
    '''

    # For performance and correctness, return unique sorted permutations generated by itertools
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
    '''

    if (not isinstance(string, str)):
      return False
    if (len(string) != self.GetStringLength()):
      return False
    # Simple and robust permutation check: compare sorted characters
    return sorted(string) == sorted(self.__string)

  def IsPalindromePermutation(self):
    r'''
    Returns True if the string is a palindrome permutation of the string that was set during creating the object.

    Returns:
      bool: True if the string is a palindrome permutation of the string that was set during creating the object.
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
    '''

    return self.GetStringLength() == len(set(self.__string))

  def Urlify(self, strip=True):
    r'''
    Returns the string with all spaces replaced by '%20'.

    Parameters:
      strip (bool): If True, the string will be stripped before replacing the spaces.

    Returns:
      str: The string with all spaces replaced by '%20'.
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
    r"""
    Returns True if the string reads the same forwards and backwards.

    Parameters:
      caseSensitive (bool): If False, comparison ignores letter case. Default is False.

    Returns:
      bool: True when the string is a palindrome, False otherwise.
    """

    text = self.__string if caseSensitive else self.__string.lower()
    return text == text[::-1]

  def CountVowels(self):
    r"""
    Returns the number of vowels (a, e, i, o, u) in the string.

    Returns:
      int: Total vowel count (case-insensitive).
    """

    return sum(1 for c in self.__string.lower() if c in "aeiou")

  def WordFrequency(self, caseSensitive=False):
    r"""
    Returns a dictionary mapping each word to its number of occurrences.

    Parameters:
      caseSensitive (bool): If False, words are lowercased before counting. Default is False.

    Returns:
      dict: Word (str) to count (int) mapping.
    """

    words = self.__string.split()
    if (not caseSensitive):
      words = [w.lower() for w in words]
    frequency = {}
    for word in words:
      frequency[word] = frequency.get(word, 0) + 1
    return frequency

  def ToTitleCase(self):
    r"""
    Returns the string in title case (the first letter of every word capitalized).

    Returns:
      str: The title-cased string.
    """

    return self.__string.title()

  def ToSnakeCase(self):
    r"""
    Returns the string converted to snake_case.

    CamelCase and space/kebab separated words become underscore separated
    lowercase words; existing underscores are preserved.

    Returns:
      str: The snake_case string.
    """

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
    r"""
    Returns True if the argument is an anagram of the stored string (ignoring spaces and case).

    Parameters:
      string (str): Candidate string to compare against the stored string.

    Returns:
      bool: True when both strings contain the same characters with the same counts.
    """

    normalize = lambda s: sorted(c for c in s.lower() if not c.isspace())
    return normalize(self.__string) == normalize(string)

  def RemoveDuplicateCharacters(self, keepFirst=True):
    r"""
    Returns the string with duplicate characters removed.

    Parameters:
      keepFirst (bool): If True keeps the first occurrence of each character, otherwise keeps the last. Default is True.

    Returns:
      str: The string with repeated characters removed.
    """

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
    r"""
    Return the longest common subsequence (LCS) of this string and another.

    Uses classic dynamic programming in O(len(a) * len(b)) time and space. The
    comparison is case-sensitive; the returned subsequence keeps the character
    order of both inputs.

    Parameters:
      other (str): The other string to compare against.

    Returns:
      str: The longest common subsequence (empty when there is none).

    Examples:
      StringsHelper("ABCBDAB").GetLongestCommonSubsequence("BDCABA")  # -> "BCBA"
    """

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
    r"""
    Return the Levenshtein (edit) distance between this string and another.

    The edit distance is the minimum number of single-character insertions,
    deletions, or substitutions needed to turn one string into the other. The
    implementation uses the two-row DP variant, so it only needs O(len(b))
    memory.

    Parameters:
      other (str): The other string to compare against.

    Returns:
      int: The edit distance (0 when the strings are identical).

    Examples:
      StringsHelper("kitten").GetLevenshteinDistance("sitting")  # -> 3
    """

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
    r"""
    Check whether the string's brackets are balanced and correctly nested.

    A stack-based scan verifies that every opening bracket has a matching
    closing bracket of the same family and that no closing bracket appears
    before its opener. Non-bracket characters are ignored.

    Parameters:
      pairs (dict, Optional): Mapping of opening to closing characters. Default is
        {"(": ")", "[": "]", "{": "}", "<": ">"}.

    Returns:
      bool: True when all brackets are balanced and properly nested.

    Examples:
      StringsHelper("a(b[c]d)e").IsBalancedBrackets()  # -> True
      StringsHelper("([)]").IsBalancedBrackets()       # -> False
    """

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
    r"""
    Returns the number of characters in the string.

    Parameters:
      ignoreWhitespace (bool): If True, whitespace characters are excluded from the count. Default is False.

    Returns:
      int: Character count.
    """

    if (ignoreWhitespace):
      return sum(1 for c in self.__string if not c.isspace())
    return len(self.__string)
if __name__ == "__main__":
  # Use the shared SafeCall from HMB.Utils (fixes the duplicated placeholder copy).
  from HMB.Utils import SafeCall as _SafeCallDemo
  def SafeCall(name, fn, *args, **kwargs):
    '''Demo wrapper delegating to HMB.Utils.SafeCall.'''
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
