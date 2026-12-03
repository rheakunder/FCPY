#!/usr/bin/env python3
"""Generate PDF files for  cfl and prb with docstrings stripped."""

import ast
from pathlib import Path

import black
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas


class DocstringStripper(ast.NodeTransformer):
    """Remove docstrings from AST."""

    def visit_FunctionDef(self, node):
        """Remove docstrings from functions."""
        self.generic_visit(node)
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body.pop(0)
        return node

    def visit_AsyncFunctionDef(self, node):
        """Remove docstrings from async functions."""
        self.generic_visit(node)
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body.pop(0)
        return node

    def visit_ClassDef(self, node):
        """Remove docstrings from classes and class variables."""
        self.generic_visit(node)
        # Remove class docstring (first item)
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body.pop(0)

        # Remove any remaining string literal expressions (variable docstrings)
        i = 0
        while i < len(node.body):
            if (
                isinstance(node.body[i], ast.Expr)
                and isinstance(node.body[i].value, ast.Constant)
                and isinstance(node.body[i].value.value, str)
            ):
                node.body.pop(i)
            else:
                i += 1

        return node

    def visit_Module(self, node):
        """Remove docstrings from modules."""
        self.generic_visit(node)
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body.pop(0)
        return node


def strip_docstrings(code: str) -> str:
    """Strip all docstrings from Python code."""
    try:
        tree = ast.parse(code)
        stripper = DocstringStripper()
        new_tree = stripper.visit(tree)
        ast.fix_missing_locations(new_tree)
        unparsed = ast.unparse(new_tree)

        # Use black to reformat and ensure proper line breaks
        try:
            formatted = black.format_str(
                unparsed, mode=black.FileMode(line_length=80)
            )
            return formatted
        except Exception:
            # If black formatting fails, return the unparsed code
            return unparsed
    except Exception as e:
        print(f"Warning: Could not strip docstrings: {e}")
        return code


def code_to_pdf(code: str, pdf_path: str, title: str):
    """Convert code string to a PDF file."""
    c = canvas.Canvas(pdf_path, pagesize=letter)
    width, height = letter

    # Set up margins and positions
    margin_top = 0.5 * inch
    margin_left = 0.5 * inch
    line_height = 10

    # Add title
    c.setFont("Helvetica-Bold", 14)
    c.drawString(margin_left, height - margin_top, title)

    # Start code below title
    y_position = height - margin_top - 25

    # Set font for code
    c.setFont("Courier", 8)

    # Split code into lines
    lines = code.split("\n")

    page_num = 1
    lines_on_page = 0
    max_lines_per_page = int((height - margin_top - 60) / line_height)

    for line_num, line in enumerate(lines, 1):
        # Handle page breaks
        if lines_on_page > 0 and lines_on_page % max_lines_per_page == 0:
            # Draw page number
            c.setFont("Helvetica", 8)
            c.drawString(margin_left, 20, f"Page {page_num}")
            c.showPage()

            # Start new page
            c.setFont("Courier", 8)
            page_num += 1
            y_position = height - margin_top - 40
            lines_on_page = 0

        # Draw line number
        line_num_str = f"{line_num:5d}"
        c.setFillColorRGB(0.7, 0.7, 0.7)
        c.drawString(margin_left, y_position, line_num_str)

        # Draw code
        c.setFillColorRGB(0, 0, 0)
        c.drawString(margin_left + 35, y_position, line)

        # Move to next line
        y_position -= line_height
        lines_on_page += 1

    # Draw final page number
    c.setFont("Helvetica", 8)
    c.drawString(margin_left, 20, f"Page {page_num}")

    c.save()


def main():
    """Generate PDFs for all CFL and PRB modules."""
    source_root = Path(__file__).parent.parent / "src" / "fcpy"
    output_root = Path(__file__).parent.parent / "doc" / "module_pdfs"
    package_names = ("cfl", "prb")

    output_root.mkdir(parents=True, exist_ok=True)

    total_modules = 0
    total_created = 0
    for package_name in package_names:
        package_dir = source_root / package_name
        package_output_dir = output_root / package_name
        package_output_dir.mkdir(parents=True, exist_ok=True)

        py_files = sorted(
            [
                file_path
                for file_path in package_dir.rglob("*.py")
                if file_path.name not in ("__init__.py",)
                and not file_path.name.startswith("_")
            ]
        )

        print(f"Found {len(py_files)} modules in {package_dir}")

        for py_file in py_files:
            relative_path = py_file.relative_to(package_dir)
            relative_module_path = relative_path.with_suffix("")
            print(f"Processing {package_name}/{relative_module_path}...")

            with open(py_file, encoding="utf-8") as source_file:
                code = source_file.read()

            stripped_code = strip_docstrings(code)

            pdf_path = package_output_dir / relative_path.with_suffix(".pdf")
            pdf_path.parent.mkdir(parents=True, exist_ok=True)
            rel_paths = ".".join(relative_module_path.parts)
            title = f"""Module:fcpy.{package_name}.{rel_paths}"""

            try:
                code_to_pdf(stripped_code, str(pdf_path), title)
                total_created += 1
                print(f"  ✓ Created {pdf_path.relative_to(output_root)}")
            except Exception as e:
                print(f"  ✗ Error creating PDF: {e}")

        total_modules += len(py_files)

    print(
        "\nDone! "
        f"""Generated {total_created} PDF files for
        {total_modules} modules in {output_root}"""
    )


if __name__ == "__main__":
    main()
