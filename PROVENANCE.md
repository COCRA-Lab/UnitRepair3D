# Repository provenance

This is the canonical **UnitRepair3D** repository. It is not a second publication fork.

Before the first GitHub publication, the existing research repository was cleaned **in place**. The pre-cleanup state was backed up outside the repository as a Git bundle, after which the reachable history was rewritten to remove internal execution traces, shared-server absolute paths, failed infrastructure logs, and process-only submission-planning notes that should not be part of a public artifact.

The rewrite preserves the scientific payload that matters for review and reproduction:

- all `src/` implementation files;
- all declarative `specs/`;
- all 74 unit tests;
- frozen preregistration/protocol JSON files;
- experiment runners and summarizers;
- committed raw/aggregate result artifacts needed by the strict verifier;
- verifier-backed paper tables and figures;
- the public dimensional audit and method documentation;
- original Git authorship: `ChouYuanjue <2700074128@qq.com>`.

The repository additionally contains reproduction documentation, an external-asset manifest/checker, a third-party clone helper, release verification scripts, and CI configuration. Four legacy text result logs had only machine-specific absolute path prefixes converted to repository-relative paths; their numerical payloads are unchanged.

No dataset chunk, released neural-network checkpoint, private SSH key, third-party source tree, virtual environment, local execution cache, or pre-rewrite backup bundle is included in Git.

Because history rewriting changes commit IDs, old pre-publication hashes should be treated as internal archival identifiers rather than stable public references. The machine-readable preregistration files, result hashes, checkpoint hashes, dataset-chunk hashes, and verifier outputs remain the scientific provenance anchors.

Before publication, the cleaned repository is re-run through the unit tests, physical-type/spec verifiers, strict headline verifier, paper-figure verifier, path/secret scan, and Git object-policy checks. Future work should continue directly in this repository; no parallel public fork is required.
