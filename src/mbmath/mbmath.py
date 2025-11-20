import dataclasses
import typing as tp

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
from scipy.interpolate import CubicHermiteSpline

matplotlib.use("qtagg")

# length of all tangent lines
TANGENT_LINE_LEN = 1

# if xrange not specified, additional DX ratio to add on the right and left
LATERAL_X_BORDER_RATIO = 0.05

# the more points, the smoother the plotted curves
SPLINE_EVAL_POINTS = 200


@dataclasses.dataclass
class Point:
    """Single point definition"""

    x: float
    y: float
    dy: float
    show_tangent: bool = True


@dataclasses.dataclass
class PlotDef:
    """
    Small data class to hold the plot definition as a list of points
    """
    points: list[Point]

    def __init__(self, points: list[Point]):
        # check that points have increasing x values
        if not all(points[i].x < points[i + 1].x for i in range(len(points) - 1)):
            raise ValueError("Points must have strictly increasing x values.")
        self.points = points

    # utility method to access all x,y,dy at once as tuple numpy arrays
    def as_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return x, y, dy as numpy arrays"""
        x = np.array([p.x for p in self.points])
        y = np.array([p.y for p in self.points])
        dy = np.array([p.dy for p in self.points])
        return x, y, dy

    def fit_spline(self):
        """Create spline from points data"""
        x, y, dy = self.as_arrays()
        return CubicHermiteSpline(x, y, dy)


def style_axis_for_math(ax: Axes):
    """
    Grooms the graph to look like a math textbook
    """
    # 1:1 aspect ratio
    ax.set_aspect("equal")

    # X=0 and Y=0 axes
    # https://matplotlib.org/stable/gallery/spines/centered_spines_with_arrows.html
    # Move the left and bottom spines to x = 0 and y = 0, respectively.
    ax.spines[["left", "bottom"]].set_position(("data", 0))
    # Hide the top and right spines.
    ax.spines[["top", "right"]].set_visible(False)
    # Draw arrows (as black triangles: ">k"/"^k") at the end of the axes.  In each
    # case, one of the coordinates (0) is a data coordinate (i.e., y = 0 or x = 0,
    # respectively) and the other one (1) is an axes coordinate (i.e., at the very
    # right/top of the axes).  Also, disable clipping (clip_on=False) as the marker
    # actually spills out of the Axes.
    ax.plot(1, 0, ">k", transform=ax.get_yaxis_transform(), clip_on=False)
    ax.plot(0, 1, "^k", transform=ax.get_xaxis_transform(), clip_on=False)

    # Grid
    # draw grid at dx=dy=1
    ax.xaxis.set_major_locator(MultipleLocator(1.0))
    ax.yaxis.set_major_locator(MultipleLocator(1.0))
    ax.grid(visible=True, which="major", linestyle="dotted", linewidth=0.5)
    # draw subgrid at dx=dy=.5
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(visible=True, which="minor", linestyle="dotted", linewidth=0.3)
    # hide minor ticks
    ax.tick_params(axis="both", which="minor", length=0)

    # Labels for axes
    ax.set_xlabel("x", loc="right")
    ax.set_ylabel("y", loc="top")

def compute_plot_x_borders(*pdefs: PlotDef) -> tuple[float, float]:
    if not pdefs:
        raise ValueError("At least one PlotDef is required to compute x borders.")
    xmin = min(pdef.points[0].x for pdef in pdefs)
    xmax = max(pdef.points[-1].x for pdef in pdefs)
    lateral_border = (xmax - xmin) * LATERAL_X_BORDER_RATIO
    plot_xmin = xmin - lateral_border
    plot_xmax = xmax + lateral_border
    return plot_xmin, plot_xmax


def plot_with_tangent(pdef: PlotDef, ax: Axes, xrange: tuple[float, float] | None = None, line_args: tp.Optional[dict] = None, show_tangents: bool=True, tangent_args: tp.Optional[dict] = None):
    """
    Plot the given definition on the target Axes
    """
    # compute plot borders
    if xrange is None:
        plot_xmin, plot_xmax = compute_plot_x_borders(pdef)
    else:
        plot_xmin, plot_xmax = xrange
    ax.set_xlim(plot_xmin, plot_xmax)

    # compute and plot main curve
    line_args_complete: dict[str, tp.Any] = {
        "color": "black",
        "linestyle": "-",
        "linewidth": 1,
    } | (line_args or {})

    spline = pdef.fit_spline()
    xfine = np.linspace(plot_xmin, plot_xmax, SPLINE_EVAL_POINTS)
    spline_y = spline(xfine)
    ax.plot(xfine, spline_y, **line_args_complete)

    if show_tangents:
        # plot tangent evaluation points if show_tangent is True
        line_points_args = { "marker": "+" , "markersize": 10, "color": line_args_complete["color"], "linestyle": "" }
        pdef_tangent_x = np.array([p.x for p in pdef.points if p.show_tangent])
        pdef_tangent_y = np.array([p.y for p in pdef.points if p.show_tangent])
        ax.plot(pdef_tangent_x, pdef_tangent_y, **line_points_args)

        # plot tangent lines
        tangent_args = {
            "color": "blue",
            "linestyle": "-",
            "linewidth": 2,
        } | (tangent_args or {})

        for point in pdef.points:
            if point.show_tangent:
                # compute tangent xmin & xmax to accomodate the target length
                DX = 1 / (1 + point.dy**2) ** 0.5
                dx = np.array([-DX, +DX])
                ytan = point.y + point.dy * dx
                ax.plot(point.x + dx, ytan, linestyle="-", color="blue", linewidth=2)


def plot_several_lines(*pdefs: PlotDef, ax: Axes, xrange: tuple[float, float] | None = None):
    """
    Plot several definitions on the target Axes
    """
    # compute plot borders
    if xrange is None:
        plot_xmin, plot_xmax = compute_plot_x_borders(*pdefs)
    else:
        plot_xmin, plot_xmax = xrange
    ax.set_xlim(plot_xmin, plot_xmax)

    # plot each definition, but not the tangents
    for pdef in pdefs:
        spline = pdef.fit_spline()
        xfine = np.linspace(plot_xmin, plot_xmax, SPLINE_EVAL_POINTS)
        spline_y = spline(xfine)
        ax.plot(xfine, spline_y, color="black", linestyle="-", linewidth=1)


if __name__ == "__main__":
    pd = PlotDef(
        [
            Point(x=-6, y=0, dy=2, show_tangent=True),
            Point(x=-5, y=2.5, dy=1.5, show_tangent=False),
            Point(x=-4, y=3.5, dy=0, show_tangent=True),
            Point(x=-2, y=0.5, dy=-4, show_tangent=True),
            Point(x=-1, y=-1.5, dy=0, show_tangent=True),
            Point(x=1, y=0, dy=0.5, show_tangent=True),
            Point(x=2, y=0.5, dy=0, show_tangent=True),
            Point(x=3, y=0, dy=-1.5, show_tangent=False),
            Point(x=4, y=-1.5, dy=-3, show_tangent=True),
            Point(x=6, y=-2.5, dy=0.5, show_tangent=True),
        ],
    )
    pd2 = PlotDef(
        [
            Point(x=-6, y=3, dy=-2),
            Point(x=-2, y=0.5, dy=2),
            Point(x=1, y=0, dy=-0.5),
            Point(x=3, y=-3, dy=-0.5),
            Point(x=4, y=-1.5, dy=1),
            Point(x=6, y=0, dy=0),
        ],
    )

    fig, axes = plt.subplots(nrows=2, squeeze=True)
    fig.suptitle("Bonne fête Maman !")
    fig.tight_layout()
    for ax in axes:
        style_axis_for_math(ax)

    # exemple 1: plot with tangent lines
    axes[0].set_title("Plot with tangent lines")
    plot_with_tangent(pd, axes[0], xrange=(-7, 7))
    axes[0].annotate("hidden tangent", xy=(-5, 2.5), xytext=(-6, 3), arrowprops=dict(arrowstyle="->", color="red"))

    # example 2: plot several lines without tangents
    axes[1].set_title("Plot several lines without tangents")
    xlims = compute_plot_x_borders(pd, pd2)
    plot_with_tangent(pd, axes[1], xrange=xlims, show_tangents=False, line_args={"color": "red", "linestyle": "--"})
    plot_with_tangent(pd2, axes[1], xrange=xlims, show_tangents=False, line_args={"color": "blue", "linestyle": "-."})

    plt.show()
