from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs
w = WorkspaceClient(profile='End to End Recommender')
base = '/Workspace/Users/shudulesley@gmail.com/end_to_end_recommender/src'
resp = w.jobs.submit(
    run_name='model-serving-v2',
    tasks=[jobs.SubmitTask(task_key='serving', notebook_task=jobs.NotebookTask(notebook_path=f'{base}/05_model_serving.py'))]
)
print(resp.run_id)
