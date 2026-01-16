"""
Pydantic Schema Bundler

Bundles multiple Pydantic model files into a single output file,
stripping methods/validators and removing unused imports.
"""

import ast
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PydanticModel:
    """Represents a parsed Pydantic model."""

    name: str
    bases: list[str]
    body: list[ast.stmt]
    source_file: Path


@dataclass
class ParsedModule:
    """Represents a parsed Python module."""

    path: Path
    imports: list[ast.Import | ast.ImportFrom]
    models: list[PydanticModel]
    other_stmts: list[ast.stmt]  # Type aliases, constants, etc.


@dataclass
class BundleContext:
    """Context for the bundling process."""

    base_paths: list[Path] = field(default_factory=list)
    processed_files: set[Path] = field(default_factory=set)
    all_models: dict[str, PydanticModel] = field(default_factory=dict)
    all_imports: list[ast.Import | ast.ImportFrom] = field(default_factory=list)
    other_stmts: list[ast.stmt] = field(default_factory=list)
    local_module_prefixes: list[str] = field(default_factory=list)


def is_pydantic_model_class(node: ast.ClassDef, known_models: set[str]) -> bool:
    """Check if a class definition is likely a Pydantic model."""
    pydantic_bases = {"BaseModel", "OutputModel"}
    # Include any class we've already identified as a Pydantic model
    all_bases = pydantic_bases | known_models

    for base in node.bases:
        if isinstance(base, ast.Name) and base.id in all_bases:
            return True
        if isinstance(base, ast.Attribute) and base.attr in all_bases:
            return True
    return False


def strip_methods_and_validators(class_body: list[ast.stmt]) -> list[ast.stmt]:
    """Remove all methods and validators from a class body, keeping only field definitions."""
    stripped_body: list[ast.stmt] = []

    for stmt in class_body:
        # Keep annotated assignments (field definitions)
        if isinstance(stmt, ast.AnnAssign):
            stripped_body.append(stmt)
        # Keep simple assignments (like model_config = ...)
        elif isinstance(stmt, ast.Assign):
            stripped_body.append(stmt)
        # Keep class-level constants and type aliases
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            # This is a docstring or similar
            stripped_body.append(stmt)
        # Skip FunctionDef (methods), AsyncFunctionDef, and decorated items (validators)

    # If body is empty, add pass statement
    if not stripped_body:
        stripped_body.append(ast.Pass())

    return stripped_body


def parse_module(file_path: Path, known_models: set[str] | None = None) -> ParsedModule:
    """Parse a Python module and extract Pydantic models."""
    if known_models is None:
        known_models = set()

    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imports: list[ast.Import | ast.ImportFrom] = []
    models: list[PydanticModel] = []
    other_stmts: list[ast.stmt] = []
    all_classes: list[ast.ClassDef] = []

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(node)
        elif isinstance(node, ast.ClassDef):
            all_classes.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            # Type aliases or module-level constants
            other_stmts.append(node)

    # Process classes in multiple passes to handle inheritance chains
    # within the same file
    local_models: set[str] = set(known_models)
    changed = True
    while changed:
        changed = False
        for node in all_classes:
            if node.name not in local_models and is_pydantic_model_class(node, local_models):
                local_models.add(node.name)
                changed = True

    # Now extract the Pydantic models
    for node in all_classes:
        if node.name in local_models:
            bases = []
            for base in node.bases:
                if isinstance(base, ast.Name):
                    bases.append(base.id)
                elif isinstance(base, ast.Attribute):
                    bases.append(ast.unparse(base))

            stripped_body = strip_methods_and_validators(node.body)
            models.append(
                PydanticModel(
                    name=node.name,
                    bases=bases,
                    body=stripped_body,
                    source_file=file_path,
                )
            )

    return ParsedModule(
        path=file_path, imports=imports, models=models, other_stmts=other_stmts
    )


def resolve_import_path(
    import_node: ast.ImportFrom, base_paths: list[Path]
) -> Path | None:
    """Try to resolve an import to a file path."""
    if import_node.module is None:
        return None

    module_parts = import_node.module.split(".")
    relative_path = Path(*module_parts).with_suffix(".py")

    for base_path in base_paths:
        full_path = base_path / relative_path
        if full_path.exists():
            return full_path

    return None


def is_local_import(
    import_node: ast.Import | ast.ImportFrom, local_prefixes: list[str]
) -> bool:
    """Check if an import is from a local module that should be followed."""
    if isinstance(import_node, ast.ImportFrom) and import_node.module:
        return any(import_node.module.startswith(prefix) for prefix in local_prefixes)
    return False


def collect_used_names(models: list[PydanticModel]) -> set[str]:
    """Collect all names used in model definitions."""
    used_names: set[str] = set()

    class NameCollector(ast.NodeVisitor):
        def visit_Name(self, node: ast.Name) -> None:
            used_names.add(node.id)
            self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            # Collect the root name of attribute access
            current = node
            while isinstance(current, ast.Attribute):
                current = current.value
            if isinstance(current, ast.Name):
                used_names.add(current.id)
            self.generic_visit(node)

        def visit_Constant(self, node: ast.Constant) -> None:
            # Handle string annotations (forward references)
            if isinstance(node.value, str):
                # Try to extract type names from string annotations
                try:
                    parsed = ast.parse(node.value, mode="eval")
                    self.visit(parsed)
                except SyntaxError:
                    pass
            self.generic_visit(node)

    collector = NameCollector()
    for model in models:
        for base in model.bases:
            # Handle dotted bases like "module.ClassName"
            base_name = base.split(".")[0] if "." in base else base
            used_names.add(base_name)
        for stmt in model.body:
            collector.visit(stmt)

    return used_names


def collect_used_names_from_stmts(stmts: list[ast.stmt]) -> set[str]:
    """Collect all names used in statements."""
    used_names: set[str] = set()

    class NameCollector(ast.NodeVisitor):
        def visit_Name(self, node: ast.Name) -> None:
            used_names.add(node.id)
            self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            current = node
            while isinstance(current, ast.Attribute):
                current = current.value
            if isinstance(current, ast.Name):
                used_names.add(current.id)
            self.generic_visit(node)

    collector = NameCollector()
    for stmt in stmts:
        collector.visit(stmt)

    return used_names


def filter_unused_imports(
    imports: list[ast.Import | ast.ImportFrom],
    used_names: set[str],
    local_prefixes: list[str],
) -> list[ast.Import | ast.ImportFrom]:
    """Filter out unused imports."""
    filtered: list[ast.Import | ast.ImportFrom] = []

    for imp in imports:
        if isinstance(imp, ast.Import):
            # Keep only used imports
            used_aliases = []
            for alias in imp.names:
                name = alias.asname if alias.asname else alias.name.split(".")[0]
                if name in used_names:
                    used_aliases.append(alias)
            if used_aliases:
                new_imp = ast.Import(names=used_aliases)
                filtered.append(new_imp)

        elif isinstance(imp, ast.ImportFrom):
            # Skip local imports (they've been inlined)
            if is_local_import(imp, local_prefixes):
                continue

            # Keep only used imports
            used_aliases = []
            for alias in imp.names:
                name = alias.asname if alias.asname else alias.name
                if name in used_names:
                    used_aliases.append(alias)
            if used_aliases:
                new_imp = ast.ImportFrom(
                    module=imp.module, names=used_aliases, level=imp.level
                )
                filtered.append(new_imp)

    return filtered


def deduplicate_imports(
    imports: list[ast.Import | ast.ImportFrom],
) -> list[ast.Import | ast.ImportFrom]:
    """Deduplicate imports, merging from imports from the same module."""
    from_imports: dict[str | None, dict[str, ast.alias]] = {}
    regular_imports: dict[str, ast.alias] = {}

    for imp in imports:
        if isinstance(imp, ast.Import):
            for alias in imp.names:
                key = alias.asname if alias.asname else alias.name
                if key not in regular_imports:
                    regular_imports[key] = alias
        elif isinstance(imp, ast.ImportFrom):
            module_key = (imp.module, imp.level)
            if module_key not in from_imports:
                from_imports[module_key] = {}
            for alias in imp.names:
                key = alias.asname if alias.asname else alias.name
                if key not in from_imports[module_key]:
                    from_imports[module_key][key] = alias

    result: list[ast.Import | ast.ImportFrom] = []

    # Add regular imports
    if regular_imports:
        result.append(ast.Import(names=list(regular_imports.values())))

    # Add from imports
    for (module, level), aliases in sorted(from_imports.items(), key=lambda x: x[0][0] or ""):
        result.append(
            ast.ImportFrom(module=module, names=list(aliases.values()), level=level)
        )

    return result


def process_file(file_path: Path, ctx: BundleContext) -> None:
    """Process a file and follow its local imports."""
    if file_path in ctx.processed_files:
        return

    ctx.processed_files.add(file_path)
    # Pass known model names to handle inheritance from imported models
    known_models = set(ctx.all_models.keys())
    parsed = parse_module(file_path, known_models)

    # Add models
    for model in parsed.models:
        if model.name not in ctx.all_models:
            ctx.all_models[model.name] = model

    # Add other statements
    ctx.other_stmts.extend(parsed.other_stmts)

    # Collect imports and follow local ones
    for imp in parsed.imports:
        if is_local_import(imp, ctx.local_module_prefixes):
            # Try to resolve and process the local import
            if isinstance(imp, ast.ImportFrom):
                resolved_path = resolve_import_path(imp, ctx.base_paths)
                if resolved_path:
                    process_file(resolved_path, ctx)
        else:
            ctx.all_imports.append(imp)


def collect_type_references(model: PydanticModel) -> set[str]:
    """Collect all type names referenced in a model's fields."""
    referenced: set[str] = set()

    class TypeCollector(ast.NodeVisitor):
        def visit_Name(self, node: ast.Name) -> None:
            referenced.add(node.id)
            self.generic_visit(node)

        def visit_Constant(self, node: ast.Constant) -> None:
            # Handle string annotations (forward references)
            if isinstance(node.value, str):
                # Extract potential type names
                try:
                    parsed = ast.parse(node.value, mode="eval")
                    self.visit(parsed)
                except SyntaxError:
                    pass
            self.generic_visit(node)

    collector = TypeCollector()
    for stmt in model.body:
        collector.visit(stmt)

    # Also add base classes
    for base in model.bases:
        base_name = base.split(".")[-1] if "." in base else base
        referenced.add(base_name)

    return referenced


def generate_output(ctx: BundleContext) -> str:
    """Generate the bundled output file."""
    # Collect all used names from models
    models_list = list(ctx.all_models.values())
    used_names = collect_used_names(models_list)

    # Also collect names from other statements
    used_names.update(collect_used_names_from_stmts(ctx.other_stmts))

    # Add model names themselves (they might be referenced by other models)
    for model in models_list:
        used_names.add(model.name)

    # Filter and deduplicate imports
    filtered_imports = filter_unused_imports(
        ctx.all_imports, used_names, ctx.local_module_prefixes
    )
    deduped_imports = deduplicate_imports(filtered_imports)

    # Build the output AST
    output_body: list[ast.stmt] = []

    # Add imports
    output_body.extend(deduped_imports)

    # Add other statements (type aliases, etc.)
    output_body.extend(ctx.other_stmts)

    # Build dependency graph for topological sort
    dependencies: dict[str, set[str]] = {}
    for model in models_list:
        refs = collect_type_references(model)
        # Only keep references to models we have
        deps = {r for r in refs if r in ctx.all_models and r != model.name}
        dependencies[model.name] = deps

    # Topological sort with cycle detection (cycles use forward references)
    sorted_models: list[str] = []
    visited: set[str] = set()
    temp_visited: set[str] = set()

    def topo_visit(name: str) -> None:
        if name in visited:
            return
        if name in temp_visited:
            # Cycle detected - this is okay, we'll use forward references
            return
        temp_visited.add(name)
        for dep in dependencies.get(name, set()):
            topo_visit(dep)
        temp_visited.discard(name)
        visited.add(name)
        sorted_models.append(name)

    for model_name in dependencies:
        topo_visit(model_name)

    # Add models in sorted order
    for model_name in sorted_models:
        model = ctx.all_models[model_name]
        class_def = ast.ClassDef(
            name=model.name,
            bases=[ast.Name(id=base.split(".")[-1], ctx=ast.Load()) for base in model.bases],
            keywords=[],
            body=model.body,
            decorator_list=[],
        )
        output_body.append(class_def)

    # Fix missing line numbers
    ast.fix_missing_locations(ast.Module(body=output_body, type_ignores=[]))

    # Generate source code
    return ast.unparse(ast.Module(body=output_body, type_ignores=[]))


def bundle(
    input_files: list[Path],
    output_file: Path,
    base_paths: list[Path] | None = None,
    local_module_prefixes: list[str] | None = None,
) -> None:
    """
    Bundle multiple Pydantic model files into a single output file.

    Args:
        input_files: List of input Python files containing Pydantic models
        output_file: Output file path for the bundled models
        base_paths: Base paths for resolving local imports
        local_module_prefixes: Module prefixes to treat as local (e.g., ["lapiaza.schemas"])
    """
    if base_paths is None:
        base_paths = []

    if local_module_prefixes is None:
        local_module_prefixes = []

    ctx = BundleContext(
        base_paths=base_paths,
        local_module_prefixes=local_module_prefixes,
    )

    # Process all input files
    for input_file in input_files:
        process_file(input_file, ctx)

    # Generate output
    output_source = generate_output(ctx)

    # Write output file
    output_file.write_text(output_source, encoding="utf-8")


def bundle_from_args() -> None:
    """Entry point for CLI usage."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Bundle Pydantic models into a single file"
    )
    parser.add_argument("input_files", nargs="+", type=Path, help="Input Python files")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output file")
    parser.add_argument(
        "-b",
        "--base-path",
        type=Path,
        action="append",
        default=[],
        help="Base paths for resolving imports (can be specified multiple times)",
    )
    parser.add_argument(
        "-p",
        "--local-prefix",
        action="append",
        default=[],
        help="Local module prefixes to follow (can be specified multiple times)",
    )

    args = parser.parse_args()

    bundle(
        input_files=args.input_files,
        output_file=args.output,
        base_paths=args.base_path,
        local_module_prefixes=args.local_prefix,
    )


if __name__ == "__main__":
    bundle_from_args()
