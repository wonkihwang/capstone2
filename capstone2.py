import pandas as pd
import ast
from collections import Counter
from bokeh.plotting import figure, show, output_notebook
from bokeh.models import ColumnDataSource, HoverTool, LinearColorMapper, ColorBar, LabelSet
from bokeh.transform import factor_cmap, transform, cumsum
from bokeh.palettes import Viridis256, Blues8, Category10, Category20
from bokeh.layouts import column
from math import pi

df = pd.read_csv('./dataset/data_science_job_posts_2025.csv')

# Data Cleaning
df['skills'] = df['skills'].apply(lambda x: ast.literal_eval(x) if pd.notnull(x) else [])
df['skills'] = df['skills'].apply(lambda skills: [skill.strip().lower() for skill in skills])
df = df[df['skills'].map(len) > 0]
df = df.dropna(subset=['job_title', 'seniority_level', 'industry'])

def plot_bokeh_bar(skill_data, title):
    if not skill_data:
        return None
    skills, counts = zip(*skill_data)
    source = ColumnDataSource(data=dict(skills=skills, counts=counts))
    
    p = figure(y_range=skills[::-1], height=400, width=700, title=title,
               toolbar_location="right", tools="pan,wheel_zoom,box_zoom,reset,save")

    color_mapper = factor_cmap(field_name='skills', 
                               palette=Viridis256[:len(skills)*10:10], 
                               factors=skills)

    p.hbar(y='skills', right='counts', height=0.8, source=source, 
           color=color_mapper, line_color="white")

    p.xgrid.grid_line_color = "gray"
    p.xgrid.grid_line_dash = [6, 4]
    p.xaxis.axis_label = "Count"
    p.yaxis.axis_label = "Skills"

    hover = HoverTool(tooltips=[("Skill", "@skills"), ("Count", "@counts")])
    p.add_tools(hover)
    return p

# 1. Top 10 Most Common Skills
all_skills = [skill for sublist in df['skills'] for skill in sublist]
skill_counts = Counter(all_skills)
top_10_skills = skill_counts.most_common(10)

p1 = plot_bokeh_bar(top_10_skills, "Top Skills in Job Market")

# 2. Role-Based Skill Analysis
def extract_top_skills(dataframe, keyword):
    subset = dataframe[dataframe['job_title'].str.contains(keyword, case=False, na=False)]
    skills_list = [skill for sublist in subset['skills'] for skill in sublist]
    return Counter(skills_list).most_common(10)

ds_skills = extract_top_skills(df, 'Data Scientist')
ml_skills = extract_top_skills(df, 'Machine Learning Engineer')

plot_ds = plot_bokeh_bar(ds_skills, "Top Skills - Data Scientist")
plot_ml = plot_bokeh_bar(ml_skills, "Top Skills - Machine Learning Engineer")

# 3. Seniority Analysis
order = ['junior', 'midlevel', 'senior', 'lead']
df['seniority_level'] = pd.Categorical(df['seniority_level'], categories=order, ordered=True)
df = df.sort_values('seniority_level')

seniority_counts = df['seniority_level'].value_counts().reindex(order).reset_index()
seniority_counts.columns = ['level', 'value']

total_s = seniority_counts['value'].sum()
seniority_counts['percentage'] = (seniority_counts['value'] / total_s * 100).round(1).astype(str) + '%'
seniority_counts['legend_label'] = seniority_counts['level'] + ": " + seniority_counts['value'].astype(str) + " (" + seniority_counts['percentage'] + ")"

seniority_counts['angle'] = seniority_counts['value'] / total_s * 2 * pi
seniority_counts['color'] = Category10[4]

source_s = ColumnDataSource(seniority_counts)

p4 = figure(height=500, width=900, 
           title="Job Distribution by Seniority", 
           toolbar_location="right",
           x_range=(-0.7, 0.7))

p4.wedge(x=0, y=1, radius=0.4,
        start_angle=cumsum('angle', include_zero=True), end_angle=cumsum('angle'),
        line_color="white", fill_color='color', 
        legend_field='legend_label', source=source_s)

p4.axis.visible = False
p4.grid.grid_line_color = None

jrmid_df = df[df['seniority_level'].str.contains('junior|mid', case=False, na=False)]
senior_df = df[df['seniority_level'].str.contains('senior|lead', case=False, na=False)]

jrmid_skills_top10 = Counter([s for sub in jrmid_df['skills'] for s in sub]).most_common(10)
senior_skills_top10 = Counter([s for sub in senior_df['skills'] for s in sub]).most_common(10)

p5 = plot_bokeh_bar(jrmid_skills_top10, "Top Skills - Junior/Mid-Level Roles")
p6 = plot_bokeh_bar(senior_skills_top10, "Top Skills - Senior/Lead Roles")

# 4. Industry Analysis
industry_counts = df['industry'].value_counts().head(10).reset_index()
industry_counts.columns = ['industry', 'value']

total_i = industry_counts['value'].sum()
industry_counts['percentage'] = (industry_counts['value'] / total_i * 100).round(1).astype(str) + '%'
industry_counts['legend_label'] = industry_counts['industry'] + ": " + industry_counts['value'].astype(str) + " (" + industry_counts['percentage'] + ")"

industry_counts['angle'] = industry_counts['value'] / total_i * 2 * pi
num_inds = len(industry_counts)
industry_counts['color'] = Category20[20][:num_inds]

source_i = ColumnDataSource(industry_counts)

p7 = figure(height=550, width=1000, 
           title="Top Hiring Industries", 
           toolbar_location="right",
           x_range=(-0.7, 0.7))

p7.wedge(x=0, y=1, radius=0.4,
        start_angle=cumsum('angle', include_zero=True), end_angle=cumsum('angle'),
        line_color="white", fill_color='color', 
        legend_field='legend_label', source=source_i)

p7.axis.visible = False
p7.grid.grid_line_color = None

def industry_skill_analysis(dataframe, industry_keyword):
    subset = dataframe[dataframe['industry'].str.contains(industry_keyword, case=False, na=False)]
    skills_list = [skill for sublist in subset['skills'] for skill in sublist]
    return Counter(skills_list).most_common(10)

top_industries = df['industry'].value_counts().head(5).index.tolist()
industry_plots = [plot_bokeh_bar(industry_skill_analysis(df, ind), f"Top Skills - {ind} Industry") for ind in top_industries]

# 5. Heatmap: Industry vs Seniority
pivot = pd.crosstab(df['industry'], df['seniority_level'])[order]
top_10_for_hm = df['industry'].value_counts().head(10).index.tolist()
pivot = pivot.loc[top_10_for_hm]

inds, sens, counts, counts_str = [], [], [], []
for i in pivot.index:
    for s in pivot.columns:
        val = pivot.loc[i, s]
        inds.append(i)
        sens.append(s)
        counts.append(val)
        counts_str.append(str(val))

source_hm = ColumnDataSource(data=dict(industry=inds, seniority=sens, count=counts, count_str=counts_str))
mapper_hm = LinearColorMapper(palette=Blues8[::-1], low=min(counts), high=max(counts))

p_hm = figure(title="Job Distribution: Industry vs Seniority",
           x_range=order, y_range=top_10_for_hm[::-1],
           x_axis_location="below", width=800, height=500, tools="hover,save")

p_hm.rect(x="seniority", y="industry", width=1, height=1, source=source_hm,
          fill_color=transform('count', mapper_hm), line_color="white")

labels = LabelSet(x='seniority', y='industry', text='count_str',
                  x_offset=-5, y_offset=-10, source=source_hm, 
                  text_font_size="10pt", text_color="black")
p_hm.add_layout(labels)

p_hm.hover.tooltips = [("Info", "@industry / @seniority"), ("Count", "@count")]

color_bar = ColorBar(color_mapper=mapper_hm, location=(0, 0))
p_hm.add_layout(color_bar, 'right')

# Show all plots in a grid layout
show(column(p1, plot_ds, plot_ml, p4, p5, p6, p7, *industry_plots, p_hm))