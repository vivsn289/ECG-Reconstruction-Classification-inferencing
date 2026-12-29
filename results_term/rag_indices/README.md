# rag_indices
What this is: Development records of how the search indices were built. An index lets the system find similar past ECGs. The index files are not here.
Open first: retrieval_compare/compare.md
What it shows: The first version (case) named the diagnosis in its text, so 98.6% of the cases found had the predicted diagnosis. Without the names (case_v2) it is 52.8%.
Files:
- case/, case_v2/, case_limit50/, textbook/: the build record of each index.
- retrieval_compare/: the comparison of case and case_v2.
