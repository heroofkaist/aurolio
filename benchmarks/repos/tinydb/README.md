# TinyDB Benchmark Fixture Repository

**Repository Name:** `tinydb`  
**Upstream URL:** `https://github.com/msiemens/tinydb`  
**Pinned Upstream Commit:** `429b27a513f0ad301632379e55667dd99865fb16` (`v4.8.0`)  
**License:** `MIT` (see `LICENSE` file)  
**Primary Language:** Python (pure standard library, 0 external dependencies)

## Purpose & Benchmark Context

This repository is vendored as a real, multi-module Python benchmark target for TokenPilot coding-agent evaluation.
It tests whether AI coding agents can accurately navigate document-store query ASTs, document schemas, and storage abstractions.

### Target Package Structure

- `tinydb/database.py`: Core `TinyDB` database class and table management.
- `tinydb/table.py`: `Table` and `Document` data structures and CRUD operations.
- `tinydb/queries.py`: Query building AST (`Query`, `QueryInstance`, `where`).
- `tinydb/storages.py`: `Storage`, `JSONStorage`, and `MemoryStorage` implementations.
- `tinydb/operations.py`: Document mutation operations (`delete`, `increment`, `decrement`, `add`, `subtract`, `set`).
- `tinydb/middlewares.py`: Storage middleware wrappers (`CachingMiddleware`).
