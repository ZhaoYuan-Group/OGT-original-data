Updated consensus sensitivity analysis
=======================================

Input:
- gbsa(2).csv (the newly uploaded updated summary data)

Script:
- consensus_two_replicates_uniform_updated.py
  Same calculation and plotting workflow as the supplied
  consensus_two_replicates_uniform(1).py. Only the input filename and output
  directory were changed to use gbsa(2).csv and avoid overwriting older results.

Generated figures:
- 11 PNG files (300 dpi)
- 11 SVG vector files

Generated tables:
- final_consensus_scores.csv
- sensitivity_analysis_ranking.csv
- sensitivity_spearman_correlation.csv
- replicate_stability.csv
- replicate_spearman_correlation.csv
- sensitivity_topN_stability.csv
- replicate_topN_stability.csv
- sensitivity_summary.csv

Important interpretation:
- In this script, GBSA1 and GBSA2 are the mean MM/GBSA energies from the two
  independent MD trajectories. The plotted GBSA_SD is the sample SD between
  these two replicate-level means (n=2), not the snapshot-level SD within each
  trajectory.
- GninaScore_SD is likewise the sample SD between the two replicate-level
  composite Gnina scores.
- The per-trajectory snapshot SDs are in the GBSA input summary columns
  GBSA1Std and GBSA2Std, and are not the error bars used in figures 2 and 8.
- The script preserves the original calculation logic, including the
  conditional swap of CNN_pose2 / CNN_affinity2 when their numeric ranges
  indicate swapped headers.
