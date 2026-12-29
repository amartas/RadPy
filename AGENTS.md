# AGENTS.md

This is the guidance for AI agents for RadPy.  Go to `docs/` for documentation on the project.  Not all information is listed in this document.  If an exact fact, value, or other piece of information is important, read it from the source or documentation.

## Writing style
Use ASD-STE100 (Simplified Technical English) for all English.  This applies to documentation, commits, PRs, in-code comments, English log information, and warnings/exception/error strings.  Technical terms are allowed, for example `BoundBound_Sobolev`, "electron scattering", and "raytracing".  Use active voice, e.g. "Script A writes to Location B" instead of "Location B is written by Script A".  Use positive statements instead of double negatives.  Do not use acronyms/abbreviations that are not previously defined.  Use American spelling conventions.  Include the Oxford comma.  For lists of three or more items in code comments or docstrings, use a numbered or itemized list instead of serial commas.

These rules do not apply to names in-code, like variable and function/method names, and quoted text.  Retain naming conventions of files you edit.

## Code conventions

Each variable, function/method, or type should include the quantity it is or describes, if applicable.  Do not use names for their function in an abstract algorithm.  Names must explain themselves.  Use quantities' symbols in names if the code already defines them, e.g. `T_gas` for gas temperature and `n_e` for electron number density.  Do not use single letter names unless they are for indices that have no physical value, e.g. a loop index `i` or `j`.  Long names are better than short names that need comments.

## Comments

Comments should explain algorithms, physics, or the reasoning behind a choice.  Cite the relevant article when appropriate and do not repeat the code.  Better names are always better than comments.  Describe the current code version only.

## AI policy

"AI" refers to machine learning models, like large language models, that generate, edit, or review code.  All code contributed must be reviewed by a human.  PRs, issues, and other communications/contributions must be reviewed by a human.  Autonomous AI agents without human oversight are forbidden from contributing.  AI usage must be disclosed in PRs/issues/other communication, not in-code.