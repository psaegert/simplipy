# API reference

This page renders the declared public surface: the functions and classes in each
module's `__all__` (its constants, such as `DEFAULT_EFFORT`, are described in the
guides). Names that are reachable but not declared carry no stability promise
and are not rendered here — see the
[compatibility policy](compatibility.md) for what that means in practice.

Most work goes through `SimpliPyEngine`. `simplipy.verify`, `simplipy.promotion`
and `simplipy.mining` are power-user surfaces with documented sharp edges.

## SimpliPy Engine

::: simplipy.engine
    options:
      heading_level: 3
      show_root_toc_entry: false
      inherited_members: true

## Asset Management

<!-- Only the declared surface is rendered; the undeclared helpers in this
module are omitted deliberately. -->
::: simplipy.asset_manager
    options:
      heading_level: 3
      show_root_toc_entry: false
      members:
        - get_path
        - install_asset
        - uninstall_asset
        - list_assets
        - AssetType

## Operators

::: simplipy.operators
    options:
      heading_level: 3
      show_root_toc_entry: false

## Utilities

<!-- Only the declared surface is rendered; the undeclared helpers in this
module are omitted deliberately. -->
::: simplipy.utils
    options:
      heading_level: 3
      show_root_toc_entry: false
      members:
        - codify
        - deduplicate_rules
        - explicit_constant_placeholders
        - remap_expression
        - substitute_constants
        - construct_expressions
        - is_numeric_string
        - enumerate_expressions
        - count_expressions
        - sample_expression
        - compositions

## Normalization

::: simplipy.normalization
    options:
      heading_level: 3
      show_root_toc_entry: false

## I/O Functions

::: simplipy.io
    options:
      heading_level: 3
      show_root_toc_entry: false

## Masking

::: simplipy.masking
    options:
      heading_level: 3
      show_root_toc_entry: false

## Trust

::: simplipy.trust
    options:
      heading_level: 3
      show_root_toc_entry: false

## Compatibility

::: simplipy.compat
    options:
      heading_level: 3
      show_root_toc_entry: false

## Mining

<!-- Only the declared surface is rendered; the undeclared helpers in this
module are omitted deliberately. -->
::: simplipy.mining
    options:
      heading_level: 3
      show_root_toc_entry: false
      members:
        - CertifiedRule
        - RuleMiner
        - verify_mine
        - cross_mode_complexity

## Verification

::: simplipy.verify
    options:
      heading_level: 3
      show_root_toc_entry: false

## Promotion

<!-- The promotion internals stay private; only the entry point is public. -->
::: simplipy.promotion
    options:
      heading_level: 3
      show_root_toc_entry: false
      members:
        - promote
