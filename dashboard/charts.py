"""Chart helpers, so every figure in the dashboard has the same look."""
import plotly.graph_objects as go

BLUE, GRAY = "#257de0", "#a3a3a3"
GRID = "rgba(128,128,128,0.18)"


def _layout(fig, x_title, y_title, height):
    fig.update_layout(height=height, margin=dict(l=10, r=30, t=10, b=10), bargap=0.3,
                      showlegend=False, hoverlabel=dict(font_size=13))
    fig.update_xaxes(title=x_title, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False)
    return fig


def columns(x, y, x_title="", y_title="", height=320, fmt=",", labels=False):
    fig = go.Figure(go.Bar(
        x=x, y=y, marker_color=BLUE, marker_cornerradius=4,
        text=y if labels else None, texttemplate=f"%{{text:{fmt}}}" if labels else None,
        textposition="outside", cliponaxis=False,
        hovertemplate=f"%{{x}}: %{{y:{fmt}}}<extra></extra>"))
    fig = _layout(fig, x_title, y_title, height)
    fig.update_xaxes(showgrid=False, type="category")
    return fig


def bars(names, values, x_title="", height=320, fmt=",", highlight=None):
    """Horizontal bars, first item on top. Optionally highlight one of them."""
    colors = [BLUE if highlight is None or n == highlight else GRAY for n in names]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker_color=colors, marker_cornerradius=4,
        text=values, texttemplate=f"%{{text:{fmt}}}", textposition="outside", cliponaxis=False,
        hovertemplate=f"%{{y}}: %{{x:{fmt}}}<extra></extra>"))
    fig = _layout(fig, x_title, "", height)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[0, max(values) * 1.18])
    return fig


def line(x, y, x_title, y_title, height=320, markers=True, fmt=",.1f"):
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="lines+markers" if markers else "lines",
        line=dict(color=BLUE, width=2), marker=dict(size=9),
        hovertemplate=f"%{{x:,}}: %{{y:{fmt}}}<extra></extra>"))
    fig = _layout(fig, x_title, y_title, height)
    fig.update_yaxes(rangemode="tozero")
    return fig
