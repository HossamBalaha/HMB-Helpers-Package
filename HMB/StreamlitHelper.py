r'''
Helper module of the HMB Helpers Package covering streamlit helper.

'''

def RenderMatplotlibExport(fig, baseFileName, resetKey=""):
  r'''
  Render a Streamlit format dropdown and download button for a Matplotlib figure.

  The figure is saved to an in-memory buffer in the selected format (PNG,
  JPG, TIFF, PDF, SVG) at 300 DPI and offered through ``st.download_button``,
  so any chart in a Streamlit app gains a proper export without writing
  temporary files.

  Parameters:
    fig (matplotlib.figure.Figure): The figure to export.
    baseFileName (str): Download file name without extension.
    resetKey (str, optional): Unique Streamlit key suffix when several export
      blocks share a page. Default is "".

  Raises:
    ImportError: If streamlit is unavailable.

  Examples
  --------
  .. code-block:: python

    import matplotlib.pyplot as plt
    from HMB.StreamlitHelper import RenderMatplotlibExport

    # Inside a Streamlit script:
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [2, 1, 3])
    RenderMatplotlibExport(fig, "my-plot")

  '''

  # Import the streamlit framework lazily.
  import streamlit as st
  # Import the in-memory stream.
  import io
  # Define the mapping for save formats.
  formatMap = {
    "PNG" : (".png", "image/png", "png"),
    "JPG" : (".jpg", "image/jpeg", "jpg"),
    "TIFF": (".tiff", "image/tiff", "tiff"),
    "PDF" : (".pdf", "application/pdf", "pdf"),
    "SVG" : (".svg", "image/svg+xml", "svg"),
  }
  # Create the format selection dropdown.
  saveFormat = st.selectbox("Select Save Format", list(formatMap.keys()), index=0, key=f"format_{resetKey}")
  # Unpack the selected format triple.
  ext, mimeType, saveKwarg = formatMap[saveFormat]
  # Save the figure directly to an in-memory bytes buffer.
  buffer = io.BytesIO()
  # Render the figure into the buffer.
  fig.savefig(buffer, format=saveKwarg, bbox_inches="tight", dpi=300)
  # Read the rendered bytes.
  fileBytes = buffer.getvalue()
  # Provide the download button.
  st.download_button(label=f"Save Plot ({saveFormat})", data=fileBytes, file_name=f"{baseFileName}{ext}", mime=mimeType)


def RenderPlotlyExport(fig, baseFileName, resetKey=""):
  r'''
  Render a Streamlit format dropdown and download button for a Plotly figure.

  HTML exports embed the interactive figure; image exports (PNG, PDF, SVG,
  JPEG) go through plotly's kaleido engine and fall back to interactive HTML
  with an actionable warning when kaleido is not installed.

  Parameters:
    fig (plotly.graph_objects.Figure): The figure to export.
    baseFileName (str): Download file name without extension.
    resetKey (str, optional): Unique Streamlit key suffix when several export
      blocks share a page. Default is "".

  Raises:
    ImportError: If streamlit is unavailable.

  Examples
  --------
  .. code-block:: python

    import plotly.graph_objects as go
    from HMB.StreamlitHelper import RenderPlotlyExport

    # Inside a Streamlit script:
    fig = go.Figure(go.Scatter(x=[1, 2, 3], y=[2, 1, 3]))
    RenderPlotlyExport(fig, "my-plot")

  '''

  # Import the streamlit framework lazily.
  import streamlit as st
  # Import the in-memory stream.
  import io
  # Define the mapping for save formats.
  formatMap = {
    "HTML": (".html", "text/html", "html"),
    "PNG" : (".png", "image/png", "png"),
    "PDF" : (".pdf", "application/pdf", "pdf"),
    "SVG" : (".svg", "image/svg+xml", "svg"),
    "JPEG": (".jpg", "image/jpeg", "jpeg"),
  }
  # Create the format selection dropdown.
  saveFormat = st.selectbox("Select Save Format", list(formatMap.keys()), index=0, key=f"format_{resetKey}")
  # Unpack the selected format triple.
  ext, mimeType, saveMethod = formatMap[saveFormat]
  # Handle HTML export natively.
  if (saveMethod == "html"):
    # Embed the interactive figure.
    htmlString = fig.to_html(full_html=False, include_plotlyjs="cdn")
    # Read the encoded bytes.
    fileBytes = io.BytesIO(htmlString.encode("utf-8")).getvalue()
  else:
    # Attempt the static image export through kaleido.
    try:
      # Render the static image bytes.
      fileBytes = fig.to_image(format=saveMethod.lower())
    except Exception:
      # Warn and fall back to interactive HTML when kaleido is missing.
      st.warning("Image export requires the 'kaleido' package. Falling back to interactive HTML.")
      # Embed the interactive fallback.
      htmlString = fig.to_html(full_html=False, include_plotlyjs="cdn")
      # Read the encoded bytes.
      fileBytes = io.BytesIO(htmlString.encode("utf-8")).getvalue()
      # Override the format to the HTML fallback.
      ext, mimeType = ".html", "text/html"
  # Provide the download button.
  st.download_button(label=f"Save Plot ({saveFormat})", data=fileBytes, file_name=f"{baseFileName}{ext}", mime=mimeType)
