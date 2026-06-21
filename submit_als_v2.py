from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs
w = WorkspaceClient(profile='End to End Recommender')
base = '/Workspace/Users/shudulesley@gmail.com/end_to_end_recommender/src'
resp = w.jobs.submit(
    run_name='als-implicit-v2',
    tasks=[jobs.SubmitTask(task_key='als', notebook_task=jobs.NotebookTask(notebook_path=f'{base}/03_als_implicit.py'))]
)
print(resp.run_id)
