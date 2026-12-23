r'''
Example: comparing ensemble voting strategies on a classification committee.

This example assembles a committee of five "models" whose per-class
prediction confidences are simulated with different accuracy/reliability
profiles, then runs the package's voting strategies over their outputs:
majority, average, median, soft (probability-average), confidence-weighted,
and Borda-count voting. Each strategy elects a final class per case, and the
strategies are ranked by committee accuracy on the 200 simulated cases. The
teaching point: naive majority voting ignores HOW SURE each voter is, while
confidence- and calibration-aware strategies recover the strongest voters.
Run: python -m HMB.Examples.Ensemble_Voting_Strategies

'''

# Import the numpy library.
import numpy as np

# Import the voting helper.
from HMB.VotingHelper import VotingHelper


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the problem geometry.
  numClasses = 3
  # Resolve the case count.
  n = 200
  # Resolve the RNG.
  rng = np.random.default_rng(23)

  # Simulate the ground truth.
  y = rng.choice([0, 1, 2], size=n, p=[0.4, 0.35, 0.25])

  # Simulate five committee members with heterogeneous skill:
  # voter 0 is sharp (90% right, confident), voters 1-2 moderate, voters 3-4 weak (chance-level).
  skills = [0.90, 0.72, 0.68, 0.40, 0.33]
  # Collect the members' confidence vectors.
  confidences = []
  # Iterate over the members.
  for skill in skills:
    # Draw the per-case correctness.
    correct = (rng.random(n) < skill)
    # Resolve the confidence magnitude (sharper voters are more confident).
    sharpness = 0.55 + 0.45 * skill
    # Build the member's confidence payload.
    conf = np.full((n, numClasses), (1.0 - sharpness) / (numClasses - 1))
    # Fill the voted class's confidence.
    for i in range(n):
      # Resolve the member's vote.
      vote = y[i] if (correct[i]) else rng.choice([c for c in range(numClasses) if (c != y[i])])
      # Record the vote in the confidence payload.
      conf[i, vote] = sharpness
    # Collect the member.
    confidences.append(conf)

  # Read the hard votes (argmax of each member's confidences).
  votes = np.stack([c.argmax(axis=1) for c in confidences], axis=1)

  # Instantiate the voting helper.
  helper = VotingHelper()

  # Stage 1: hard (one-member-one-vote) majority voting.
  majority = np.array([helper.MajorityVoting(list(votes[i])) for i in range(n)])
  # Compute the majority accuracy.
  accMajority = float((majority == y).mean())
  # Print the result.
  print(f"Majority voting accuracy:        {accMajority:.4f}")

  # Stage 2: average and median voting over the raw vote codes.
  average = np.array([helper.AverageVoting(list(map(float, votes[i]))) for i in range(n)])
  # Round the averaged codes to class indices.
  averageRounded = np.clip(np.rint(average), 0, numClasses - 1).astype(int)
  # Compute the accuracy.
  accAverage = float((averageRounded == y).mean())
  # Print the result.
  print(f"Average voting accuracy:         {accAverage:.4f}")

  # Stage 3: soft voting (probability averaging over the confidence payloads).
  soft = np.array(
    [helper.SoftVoting([{c: float(confidences[m][i][c]) for c in range(numClasses)} for m in range(len(skills))]) for i
     in range(n)])
  # Compute the accuracy.
  accSoft = float((soft == y).mean())
  # Print the result.
  print(f"Soft voting accuracy:            {accSoft:.4f}")

  # Stage 4: confidence-weighted voting (votes weighted by the member's confidence).
  weights = [float(np.mean(c.max(axis=1))) for c in confidences]
  # Resolve the weighted winner per case.
  confWeighted = np.array([helper.WeightedMajorityVoting(list(votes[i]), weights) for i in range(n)])
  # Compute the accuracy.
  accConfWeighted = float((confWeighted == y).mean())
  # Print the result.
  print(f"Confidence-weighted accuracy:    {accConfWeighted:.4f} (weights: {[round(w, 3) for w in weights]})")

  # Stage 5: Borda count over the per-case class rankings (derived from confidences).
  def RankFromConf(confRow):
    r'''
    Rank classes by descending confidence.

    Parameters:
      confRow (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      # Rank classes by descending confidence (called inside its enclosing scope).
      result = RankFromConf(confRow=None)
      print(result)

    '''
    # Rank classes by descending confidence.
    order = np.argsort(-np.asarray(confRow))
    # Build the rank vector: rank[class].
    ranks = np.empty(numClasses, dtype=int)
    # Fill the ranks.
    for pos, cls in enumerate(order):
      # Position 0 = top rank.
      ranks[cls] = numClasses - 1 - pos
    # Return the ranks.
    return list(map(int, ranks))

  # Resolve the Borda winner per case.
  borda = np.array(
    [helper.BordaCountVoting([RankFromConf(confidences[m][i]) for m in range(len(skills))]) for i in range(n)])
  # Compute the accuracy.
  accBorda = float((borda == y).mean())
  # Print the result.
  print(f"Borda-count accuracy:            {accBorda:.4f}")

  # Rank the strategies.
  results = {
    "majority"    : accMajority,
    "average"     : accAverage,
    "soft"        : accSoft,
    "confWeighted": accConfWeighted,
    "borda"       : accBorda,
  }
  # Print the ranking.
  ranking = sorted(results, key=lambda k: -results[k])
  # Print the ordering.
  print(f"Strategy ranking (best first): {ranking}")

  # Audit: soft/confidence-aware voting must beat plain majority (it uses the
  # planted confidence signal), and every strategy must beat 1/3 chance.
  ok = ((results["soft"] > accMajority) or (results["confWeighted"] > accMajority)) and all(
    (v > 1.0 / numClasses) for v in results.values())
  # Print the final verdict.
  print(f"Voting strategies audit: {'PASS' if (ok) else 'FAIL'}")

  # Return the artifacts for inspection.
  return {"results": results, "ranking": ranking}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
