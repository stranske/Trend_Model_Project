# Issue #6462

- [x] Zero-return risk-free fallback. Inception masking now preserves recognized cash-proxy columns when fallback is enabled. In the first demo period, the regression test reproduced selection of `Mgr_05` and now verifies selection of `RF` with zero returns for all 12 out-of-sample months.
- [x] Missing-data drop reporting. The multi-period engine now passes the policy's dropped assets to the existing data-quality reporting. The demo regression reproduced a silent drop of `Mgr_07` and now verifies that the data-quality summary and structured warning both name the manager.
