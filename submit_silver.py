from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs
w = WorkspaceClient(profile='End to End Recommender')
resp = w.jobs.submit(run_name='silver-v2', tasks=[jobs.SubmitTask(task_key='silver', notebook_task=jobs.NotebookTask(notebook_path='/Workspace/Users/shudulesley@gmail.com/end_to_end_recommender/src/02_silver_simple.py'))])
print(f'Run: {resp.run_id}')
