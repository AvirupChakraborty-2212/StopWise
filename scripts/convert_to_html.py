"""Convert IE624_StopWise_Report.md into a beautifully styled academic HTML file and PDF."""

import base64
import os
import re
import mistune

def main():
    md_path = "IE624_StopWise_Report.md"
    html_path = "IE624_StopWise_Report.html"
    pdf_path = "IE624_StopWise_Report.pdf"

    if not os.path.exists(md_path):
        print(f"Error: {md_path} not found.")
        return

    with open(md_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    # Extract IITB logo as base64 if available
    logo_base64 = ""
    logo_path = "results/iitb_logo_0.png"
    if os.path.exists(logo_path):
        with open(logo_path, "rb") as f:
            logo_base64 = "data:image/png;base64," + base64.b64encode(f.read()).decode("utf-8")

    # Render Markdown to HTML using mistune
    markdown_parser = mistune.create_markdown(plugins=['table'])
    html_body = markdown_parser(md_text)

    # Automatically insert visual <img> tags for referenced result figures
    figure_mappings = [
        ("results/fig_stage3_ready_by_step.png", "Figure 1: Empirical readiness fraction by step index"),
        ("results/fig_e1_problem_size.png", "Figure 2: Problem size across domains (share continuing after ready and mean wasted steps)"),
        ("results/fig_e4_reward_hacking.png", "Figure 3: Method B lambda sweep and accuracy vs. effort trade-off"),
        ("results/fig_e2_e5_accuracy_vs_steps.png", "Figure 4a: Accuracy vs. Mean Steps Pareto trade-off curves"),
        ("results/fig_e3_e5_early_overrun_bars.png", "Figure 4b: Premature stop and over-run rates across methods"),
        ("results/fig_e6_transfer.png", "Figure 5: Zero-shot cross-domain stopping transfer accuracy"),
        ("results/fig_e7_calibration.png", "Figure 6: Reliability diagram and threshold sweep for readiness calibration"),
        ("results/fig_e8_ablations.png", "Figure 7: Controlled ablations on Method A and Method B"),
        ("results/fig_e9_retrieval_quality.png", "Figure 8: Step adaptation and accuracy under varying retrieval quality"),
        ("results/fig_e10_failure_taxonomy.png", "Figure 9: Six-way operational failure taxonomy breakdown"),
        ("results/fig_e11_model_comparison.png", "Figure 10: Model scale comparison (Qwen2.5-3B + StopWise vs. Untrained 7B)"),
    ]

    for img_rel_path, caption in figure_mappings:
        if os.path.exists(img_rel_path):
            img_tag = f'''
            <div class="figure-container">
                <img src="{img_rel_path}" alt="{caption}" class="report-img" />
                <p class="figure-caption"><em>{caption}</em></p>
            </div>
            '''
            # Replace markdown link references with rendered image container
            html_body = html_body.replace(f'({img_rel_path})', f'({img_rel_path}){img_tag}')

    # HTML template with academic styling matching IE624_Report.pdf
    full_html = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>IE624 Project Report - StopWise</title>
    <!-- KaTeX for crisp LaTeX math rendering -->
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
    <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
    <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js"
        onload="renderMathInElement(document.body, {{delimiters: [
            {{left: '$$', right: '$$', display: true}},
            {{left: '$', right: '$', display: false}}
        ]}});"></script>
    <style>
        @page {{
            size: A4;
            margin: 22mm 20mm 22mm 20mm;
            @bottom-right {{
                content: counter(page);
            }}
        }}
        @media print {{
            body {{
                font-size: 10.5pt;
                line-height: 1.45;
            }}
            .title-page {{
                page-break-after: always;
                height: 90vh;
                display: flex;
                flex-direction: column;
                justify-content: center;
                align-items: center;
            }}
            h1 {{
                page-break-before: always;
            }}
            .no-break {{
                page-break-inside: avoid;
            }}
            table, pre, .figure-container {{
                page-break-inside: avoid;
            }}
        }}
        body {{
            font-family: 'Times New Roman', Times, 'Nimbus Roman No9 L', serif;
            font-size: 11pt;
            line-height: 1.5;
            color: #1a1a1a;
            max-width: 820px;
            margin: 0 auto;
            padding: 30px 20px;
            background-color: #fff;
        }}
        .title-page {{
            text-align: center;
            padding-top: 30px;
            padding-bottom: 50px;
            border-bottom: 2px solid #333;
            margin-bottom: 40px;
        }}
        .iitb-logo {{
            width: 140px;
            height: auto;
            margin-bottom: 20px;
        }}
        .inst-title {{
            font-size: 16pt;
            font-weight: bold;
            letter-spacing: 1.5px;
            margin: 0;
            color: #111;
        }}
        .course-title {{
            font-size: 12pt;
            color: #444;
            margin-top: 8px;
            margin-bottom: 25px;
        }}
        .project-title {{
            font-size: 21pt;
            font-weight: bold;
            margin-top: 25px;
            margin-bottom: 35px;
            line-height: 1.25;
            color: #000;
        }}
        .meta-box {{
            margin-top: 30px;
            text-align: left;
            display: inline-block;
            font-size: 11pt;
            background-color: #fdfdfd;
            border: 1px solid #e0e0e0;
            padding: 20px 30px;
            border-radius: 4px;
        }}
        h1, h2, h3, h4 {{
            font-family: 'Times New Roman', serif;
            color: #111;
            margin-top: 1.6em;
            margin-bottom: 0.5em;
        }}
        h1 {{
            font-size: 16pt;
            border-bottom: 1.5px solid #444;
            padding-bottom: 4px;
        }}
        h2 {{
            font-size: 13.5pt;
            border-bottom: 1px solid #ddd;
            padding-bottom: 3px;
        }}
        h3 {{
            font-size: 11.5pt;
        }}
        p, li {{
            text-align: justify;
            margin-bottom: 0.6em;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 16px 0;
            font-size: 9.5pt;
        }}
        th, td {{
            border: 1px solid #777;
            padding: 6px 9px;
            text-align: left;
        }}
        th {{
            background-color: #f2f2f2;
            font-weight: bold;
        }}
        pre, code {{
            font-family: 'Courier New', Courier, monospace;
            background-color: #f8f8f8;
            font-size: 9pt;
        }}
        pre {{
            padding: 10px 14px;
            border: 1px solid #ccc;
            border-radius: 3px;
            overflow-x: auto;
            line-height: 1.35;
        }}
        code {{
            padding: 2px 4px;
        }}
        .figure-container {{
            text-align: center;
            margin: 20px auto;
        }}
        .report-img {{
            max-width: 90%;
            height: auto;
            display: block;
            margin: 10px auto;
            border: 1px solid #ccc;
            border-radius: 2px;
        }}
        .figure-caption {{
            font-size: 9.5pt;
            color: #444;
            margin-top: 6px;
            text-align: center;
        }}
        a {{
            color: #003366;
            text-decoration: none;
        }}
        a:hover {{
            text-decoration: underline;
        }}
    </style>
</head>
<body>
    <div class="title-page">
        {'<img src="' + logo_base64 + '" class="iitb-logo" alt="IIT Bombay Logo" /><br/>' if logo_base64 else ''}
        <div class="inst-title">INDIAN INSTITUTE OF TECHNOLOGY BOMBAY</div>
        <div class="course-title">IE624: Generative and Agentic AI, Autumn 2026<br/><em>Project Report</em></div>
        <div class="project-title">StopWise: Teaching Multi-Step Tool-Using AI Agents When to Stop</div>
        <div class="meta-box">
            <p style="margin: 0 0 10px 0;"><strong>Submitted by:</strong></p>
            <table style="border:none; margin:0; width:100%;">
                <tr style="border:none;"><td style="border:none; padding:3px 12px 3px 0;">Avirup Chakraborty</td><td style="border:none; padding:3px 0;"><strong>25M2120</strong></td></tr>
                <tr style="border:none;"><td style="border:none; padding:3px 12px 3px 0;">Ashish Avhad</td><td style="border:none; padding:3px 0;"><strong>25M2115</strong></td></tr>
                <tr style="border:none;"><td style="border:none; padding:3px 12px 3px 0;">Ayon Mandal</td><td style="border:none; padding:3px 0;"><strong>25N0455</strong></td></tr>
            </table>
            <p style="margin: 20px 0 0 0;"><strong>Course Instructor:</strong> Prof. Manjesh K. Hanawal</p>
        </div>
    </div>
    <div class="report-content">
        {html_body}
    </div>
</body>
</html>'''

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(full_html)

    print(f"Generated standalone styled HTML: {html_path} ({len(full_html)} bytes)")

if __name__ == "__main__":
    main()
