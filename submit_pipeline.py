from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs
w = WorkspaceClient(profile='End to End Recommender')
base = '/Workspace/Users/shudulesley@gmail.com/end_to_end_recommender/src'

resp = w.jobs.submit(
    run_name='full-pipeline-gold',
    tasks=[
        jobs.SubmitTask(task_key='silver', notebook_task=jobs.NotebookTask(notebook_path=f'{base}/02_silver_simple.py')),
        jobs.SubmitTask(task_key='gold', depends_on=[jobs.TaskDependency(task_key='silver')], notebook_task=jobs.NotebookTask(notebook_path=f'{base}/03_gold_layer_uc.py'))
    ]
)
print(f'Run: {resp.run_id}')
