
import altair as alt
import streamlit as st


def display_metric_chart(
    dataframe,
    category,
    metric,
    color="#64856A"
):

    data = dataframe.copy()

    if metric == "SSIM":

        minimum = min(
            0.0,
            float(data[metric].min())
        )

        maximum = 1.0

        number_format = ".4f"

    else:

        minimum = 0.0

        maximum = max(
            1.0,
            float(data[metric].max()) * 1.15
        )

        number_format = ".2f"

    category_order = (
        data[category].tolist()
    )

    base = alt.Chart(data).encode(

        x=alt.X(
            field=category,
            type="nominal",
            sort=category_order,
            axis=alt.Axis(
                title=None,
                labelAngle=-30 if category == "Method" else 0,
                labelLimit=150,
                labelFontSize=11,
                labelOverlap=False
            )
        ),

        y=alt.Y(
            field=metric,
            type="quantitative",
            scale=alt.Scale(
                domain=[minimum, maximum],
                zero=True,
                nice=False
            ),
            axis=alt.Axis(
                title=metric,
                grid=True
            )
        )
    )

    bars = base.mark_bar(
        color=color,
        cornerRadiusTopLeft=4,
        cornerRadiusTopRight=4,
        size=55
    ).encode(

        tooltip=[
            alt.Tooltip(
                field=category,
                type="nominal"
            ),
            alt.Tooltip(
                field=metric,
                type="quantitative",
                format=number_format
            )
        ]
    )

    labels = base.mark_text(
        dy=-10,
        fontSize=12,
        fontWeight="bold",
        color="#304B36"
    ).encode(

        text=alt.Text(
            field=metric,
            type="quantitative",
            format=number_format
        )
    )

    chart = (
        (bars + labels)
        .properties(height=300)
        .configure_view(stroke=None)
        .configure_axis(
            labelColor="#304B36",
            titleColor="#304B36",
            gridColor="#CEDDCC",
            domainColor="#CEDDCC"
        )
    )

    st.altair_chart(
        chart,
        use_container_width=True
    )
