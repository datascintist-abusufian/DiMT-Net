Voter survey checks (Tables 11 and 12, Figure 10)

Source: Garzia, D., Ferreira da Silva, F., De Angelis, A. and Maye, S. (2023).
The West European Voter (WEV) dataset: 1961-2020. European University Institute.
https://hdl.handle.net/1814/75520  Licence: CC BY 4.0.
Changes: responses were scored and summarised. No individual records are included here.

Download WEV.csv and Codebook.pdf into this folder, then run from this folder:
1. python ../code/wev_build.py WEV.csv     polarisation score for each election
2. python ../code/wev_extract.py           summaries and codebook text (needs openpyxl, pypdf)
3. python ../code/wev_individual.py        users compared with non-users (Table 12)
Then, from the code folder:
4. python analysis7_voter_surveys.py       election-level tests (Table 11)

The 1,082 entries marked UNREADABLE in wev_build_log.txt are Stata codes for
missing answers (.a to .n). They are treated as missing.
