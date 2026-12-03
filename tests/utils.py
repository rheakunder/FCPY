"""Utility functions for tests."""

import dataclasses
import datetime
import pathlib

import matrepr
import numpy as np

from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut

np.set_printoptions(precision=4, suppress=True)
matrepr.params.title = False
matrepr.params.indices = False
matrepr.params.num_after_dots = 0
matrepr.params.max_cols = 10
matrepr.params.max_rows = 10


@dataclasses.dataclass
class Report:
    """The results of a test for a module."""

    name: str
    """The name of the module."""

    points: int
    """The maximal number of points for perfect solution."""

    score: int
    """The actual score."""

    summary: str
    """The summary of the report."""

    details: str
    """The details of the report."""


type Results = dict[str, ut.FloatOrArray | None]
type Tolerances = dict[str, dict[str, ut.FloatOrArray]] | None


def result_is_none() -> Results:
    """Empty result."""
    return {"result": None}


def check_results(
    results: Results,
    benchmark: Results,
    points: int,
    atol=1e-8,
    rtol=1e-5,
    tolerances: Tolerances = None,
) -> int:
    """Compare test results with benchmark."""
    if any(results[key] is None for key in results.keys()):
        return 0
    assert results.keys() == benchmark.keys()
    if not tolerances:
        check = all(
            np.allclose(
                np.asarray(results[key]),
                np.asarray(benchmark[key]),
                atol=atol,
                rtol=rtol,
            )
            for key in results.keys()
        )
    else:
        check0 = all(
            np.allclose(
                np.asarray(results[key]),
                np.asarray(benchmark[key]),
                atol=atol,
                rtol=rtol,
            )
            for key in results.keys() - tolerances.keys()
        )
        check1 = all(
            np.allclose(
                np.asarray(results[key]),
                np.asarray(benchmark[key]),
                atol=value["atol"],
                rtol=value["rtol"],
            )
            for key, value in tolerances.items()
        )
        check = check0 and check1
    if check:
        return points
    else:
        return 0


def convert_results(results: Results) -> str:
    """Convert test output to string."""
    out = "\n"
    for key, value in results.items():
        out += key + ":"
        value = np.asarray(value)
        if not value.ndim:
            out += " " + np.array2string(value, precision=4)
        elif value.ndim <= 2:
            out += "\n" + matrepr.to_str(value)
        else:
            indices = [0] * (value.ndim - 2)
            for i in range(min(value.shape[0], matrepr.params.max_rows)):
                indices[0] = i
                out += "\n" + matrepr.to_str(value[tuple(indices)])
        out += "\n"
    return out


def make_summary(name: str, score: int, points: int) -> str:
    """Make the summary text."""
    return f"{name}, {score} points out of {points}\n"


def make_report(
    name: str,
    points: int,
    score: int,
    details: str,
) -> Report:
    """Process the result of a test."""
    summary = make_summary(name=name, score=score, points=points)
    return Report(
        name=name, points=points, score=score, summary=summary, details=details
    )


def combine_reports(name: str, reports: list[Report]) -> Report:
    """The summary of reports of function tests."""
    points = 0
    score = 0
    summary = ""
    details = ""
    for report in reports:
        points += report.points
        score += report.score
        summary += report.summary
        details += report.summary + report.details + "\n\n"
    summary = (
        make_summary(name=name, score=score, points=points) + "\n" + summary
    )
    return Report(
        name=name, points=points, score=score, summary=summary, details=details
    )


def combine_module_reports(name: str, reports: list[Report]) -> Report:
    """The summary of module reports."""
    points = 0
    score = 0
    summary = ""
    details = ""
    for report in reports:
        points += report.points
        score += report.score
        summary += make_summary(
            name=report.name, score=report.score, points=report.points
        )
        details += report.summary + "\n\n"
    summary = (
        make_summary(name=name, score=score, points=points) + "\n" + summary
    )
    return Report(
        name=name, points=points, score=score, summary=summary, details=details
    )


def save_report(
    report: Report,
    report_dir: pathlib.Path,
    student_name: str,
) -> None:
    """Save a report to a file.

    Args:
        report (Report): The results of the tests for a module.
        report_dir (Path): The directory to write the report.
        student_name (str): The name of the student.

    """
    report_dir.mkdir(parents=True, exist_ok=True)
    out = f"Report on {report.name}\n\n"
    out += student_name + "\n"
    out += str(datetime.datetime.now()) + "\n\n"
    out += report.summary
    out += "\n\n" + report.details
    file_name = report_dir / (report.name + ".txt")
    with open(file_name, "w", encoding="utf-8") as file:
        file.write(out)
    return None


def make_module_report(
    module_results,
    output_dir: pathlib.Path,
    module_name: str,
    atol: float,
    rtol: float,
    model_name: str = "",
) -> Report:
    """Make report for testing module."""
    module_dir = output_dir / module_name
    reports = []
    for results, name, points in module_results:
        file_path = module_dir / ("test_" + name + model_name + ".npz")
        benchmark = dict(np.load(file_path))
        score = check_results(
            results=results[0],
            benchmark=benchmark,
            points=points,
            atol=atol,
            rtol=rtol,
            tolerances=results[1],
        )
        output = convert_results(results=results[0])
        reports.append(
            make_report(name=name, points=points, score=score, details=output)
        )
    return combine_reports(name=module_name + model_name, reports=reports)


def eval_generator_cf(
    generator: pg.Generator,
    cf: ut.ChFunction,
    npaths: int,
    times: ut.Array,
    powers: ut.Array,
    nstd=3,
    is_cfl_log: bool = False,
) -> tuple[Results, Tolerances]:
    """Compare exact and generated characteristic function."""
    mean, std, count = pg.eval_cf(
        generator=generator, times=times, powers=powers
    )
    assert count == npaths
    exact_cf = cf(times, powers)
    exact_std = np.sqrt(((1.0 - np.abs(exact_cf) ** 2) / npaths,))
    mean_err = np.abs(exact_cf - mean) / (exact_std + 1e-10)
    std_err = 2.0 * np.abs(exact_std - std) / (exact_std + 1e-10)
    estimated_cf_title = (
        "estimated cf (real,imag)"
        if not is_cfl_log
        else "estimated cf of log (real,imag)"
    )
    exact_cf_title = (
        "exact cf (real,imag)"
        if not is_cfl_log
        else "exact cf of log (real,imag)"
    )
    std_title = "estimated std"
    mean_err_title = "mean error in stds"
    std_err_title = "std relative error"
    ignore_tols: dict[str, ut.FloatOrArray] = dict(atol=1000.0, rtol=0.0)
    results = {
        "number of paths": npaths,
        "times": times,
        "powers": powers,
        exact_cf_title: np.array([exact_cf.real, exact_cf.imag]),
        "exact std": exact_std.squeeze(),
        estimated_cf_title: np.array([mean.real, mean.imag]),
        std_title: std,
        mean_err_title: mean_err.squeeze(),
        std_err_title: std_err.squeeze(),
    }
    tols: Tolerances = {
        estimated_cf_title: dict(atol=nstd * exact_std, rtol=0.0),
        std_title: ignore_tols,
        mean_err_title: ignore_tols,
        std_err_title: ignore_tols,
    }
    return (results, tols)
