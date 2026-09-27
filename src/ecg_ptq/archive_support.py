"""Préparer les archives sauvegardées, sans entraîner et sans lire d'instructions externes."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile
import numpy as np


ARCHIVES = {
    'ptb_intra': '01_PTBXL_INTRA_20260911_081759_COMPLETE.zip',
    'ptb_inter': '02_PTBXL_INTER_20260911_101446_COMPLETE.zip',
    'mit_intra': '03_MITBIH_INTRA_A3_20260912_085305_COMPLETE.zip',
}


def resolve_mit_data(workspace, data_root=None):
    if data_root is not None:
        return data_root
    candidates=[p.parent for p in Path('/kaggle/input').rglob('100.hea') if (p.parent/'100.atr').exists()]
    local=Path('/kaggle/working/mitdb_raw')
    if not candidates and (local/'100.hea').is_file() and (local/'100.atr').is_file():
        candidates=[local]
    if len(candidates)==1:
        return str(candidates[0])
    if len(candidates)>1:
        raise ValueError(f'Plusieurs bases MIT : renseigner DATA_ROOT. {candidates}')
    # Certains Inputs Kaggle conservent les signaux WFDB dans un ZIP.
    archives=[]
    for p in Path('/kaggle/input').rglob('*.zip'):
        try:
            with zipfile.ZipFile(p) as z:
                names={PurePosixPath(n).name for n in z.namelist()}
                if {'100.hea','100.atr','100.dat'} <= names:
                    archives.append(p)
        except zipfile.BadZipFile:
            continue
    if len(archives)==1:
        target=Path(workspace)/'raw_data'
        safe_extract(archives[0],target)
        dirs=[p.parent for p in target.rglob('100.hea') if (p.parent/'100.atr').exists()]
        if len(dirs)==1:
            return str(dirs[0])
    raise FileNotFoundError('Attacher MIT-BIH WFDB (.hea/.dat/.atr ou ZIP contenant ces fichiers), puis renseigner DATA_ROOT si nécessaire. Aucun réentraînement requis.')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def safe_extract(archive, destination):
    destination=Path(destination).resolve()
    destination.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        seen=set()
        for info in z.infolist():
            name=PurePosixPath(info.filename.replace('\\','/'))
            if name.is_absolute() or '..' in name.parts or any(':' in x for x in name.parts):
                raise ValueError('Chemin ZIP non sûr : '+info.filename)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('Lien symbolique refusé dans ZIP')
            target=destination.joinpath(*name.parts).resolve()
            if not target.is_relative_to(destination):
                raise ValueError('Destination ZIP hors dossier')
            if str(target) in seen:
                raise ValueError('Entrée ZIP répétée')
            seen.add(str(target))
        # Le contrôle CRC est effectué par ZipFile pendant la lecture/extraction.
        z.extractall(destination)


def verify_manifest(root):
    path=Path(root)/'CHECKPOINTS_MANIFEST.json'
    if not path.exists():
        print('Pas de manifeste d’origine : tailles et fichiers seront vérifiés; aucune empreinte ancienne inventée.')
        return
    for entry in json.loads(path.read_text())['weights']:
        p=(Path(root)/entry['path']).resolve()
        if not p.is_relative_to(Path(root).resolve()):
            raise ValueError('Chemin du manifeste invalide')
        if sha256(p)!=entry['sha256']:
            raise ValueError('Checkpoint corrompu : '+str(p))
    print('Empreintes des checkpoints conformes au manifeste.')


def prepare_source(experiment, workspace, archive_path=None, source_root=None):
    workspace=Path(workspace)
    if source_root is not None:
        source_root=Path(source_root)
        if not source_root.is_dir():
            raise FileNotFoundError(source_root)
        # Copier pour ne jamais écrire dans les originaux /kaggle/input.
        target=workspace/'source'
        shutil.copytree(source_root,target)
    else:
        if archive_path is None:
            matches=[]
            for root in (Path('/kaggle/input'),Path('/kaggle/working')):
                if root.exists():
                    matches.extend(root.rglob(ARCHIVES[experiment]))
            matches=sorted(set(p.resolve() for p in matches))
            if len(matches)==0:
                # Kaggle peut extraire automatiquement un ZIP ajouté en Dataset.
                marker=('cv_summary.json' if experiment=='mit_intra' else
                        f"ecgformer_{'inter_patient_all' if experiment=='ptb_inter' else 'intra_patient_all_records'}_fold_1.keras")
                unpacked=list(Path('/kaggle/input').rglob(marker))
                if experiment=='mit_intra':
                    unpacked=[p for p in unpacked if p.parent.name=='A3_contexte_9_battements']
                if len(unpacked)==1:
                    return prepare_source(experiment,workspace,source_root=unpacked[0].parent.parent)
            if len(matches)!=1:
                raise FileNotFoundError(
                    f'Archive {ARCHIVES[experiment]} : {len(matches)} candidats. '
                    'Ajouter le ZIP sauvegardé comme Input Kaggle puis renseigner ARCHIVE_PATH. '
                    'Si Kaggle a déjà extrait le ZIP, renseigner SOURCE_ROOT avec son dossier racine. '
                    f'Candidats : {matches}')
            archive_path=matches[0]
        target=workspace/'source'
        safe_extract(archive_path,target)
        (workspace/'source_archive.json').write_text(json.dumps({
            'path':str(archive_path),'sha256':sha256(archive_path)},indent=2))
    # Accepter un ZIP contenant un dossier enveloppe.
    marker=('cv_summary.json' if experiment=='mit_intra' else
            f"ecgformer_{'inter_patient_all' if experiment=='ptb_inter' else 'intra_patient_all_records'}_fold_1.keras")
    candidates=list(target.rglob(marker))
    if experiment=='mit_intra':
        candidates=[p for p in candidates if p.parent.name=='A3_contexte_9_battements']
    if len(candidates)!=1:
        raise ValueError(f'Racine de modèle ambiguë/absente : {candidates}')
    root=candidates[0].parent if experiment=='mit_intra' else candidates[0].parent.parent
    verify_manifest(root.parent if experiment=='mit_intra' else root)
    for f in range(1,6):
        weights=(root/f'fold_{f}'/'best.weights.h5' if experiment=='mit_intra' else root/'checkpoints'/f'fold_{f}'/'best.weights.h5')
        if not weights.is_file() or weights.stat().st_size==0:
            raise FileNotFoundError('Meilleurs poids absents : '+str(weights))
    if experiment=='ptb_inter':
        rebuild_ptb_inter_metadata(root)
    return root


def rebuild_ptb_inter_metadata(root):
    """Reconstruction descriptive depuis les prédictions sauvées; aucun nouveau test ni réglage."""
    root=Path(root)
    protocol='inter_patient_all'
    output=root/f'ecgformer_{protocol}_5fold_oof_predictions.npz'
    summary=root/f'ecgformer_{protocol}_5fold_final_summary.json'
    if output.exists() and summary.exists():
        return
    with np.load(root/'checkpoints/fold_1/training_preprocessing.npz',allow_pickle=False) as z:
        y=z['labels']; ids=z['ecg_ids']; patients=z['patient_ids']
    n=len(y)
    probabilities=np.full(y.shape,np.nan,dtype=np.float32)
    predictions=np.full(y.shape,-1,dtype=np.int8)
    folds=np.full(n,-1,dtype=np.int8)
    rows=[]
    for f in range(1,6):
        folder=root/'checkpoints'/f'fold_{f}'
        with np.load(root/'ecgformer_final_5fold_artifacts'/f'fold_{f}_preprocessing.npz',allow_pickle=False) as z:
            parts=[z[k] for k in ('train_indices','validation_indices','test_indices')]
            thresholds=z['thresholds']
            mean,std=z['mean'],z['std']
        for a in parts:
            if a.dtype.kind not in 'iu' or len(np.unique(a))!=len(a) or a.min()<0 or a.max()>=n:
                raise ValueError('Indices invalides')
        for i,j in ((0,1),(0,2),(1,2)):
            if set(parts[i])&set(parts[j]) or set(patients[parts[i]])&set(patients[parts[j]]):
                raise ValueError('Fuite dans le protocole inter-patient')
        with np.load(folder/'training_preprocessing.npz',allow_pickle=False) as z:
            for key,value in [('labels',y),('ecg_ids',ids),('patient_ids',patients),('mean',mean),('std',std)]:
                if not np.array_equal(z[key],value):
                    raise ValueError('Artefacts incompatibles entre plis : '+key)
        with np.load(folder/'test_predictions.npz',allow_pickle=False) as z:
            idx=z['indices']; p=z['probabilities']
            if not np.array_equal(idx,parts[2]) or not np.array_equal(z['y'],y[idx]) or not np.array_equal(z['thresholds'],thresholds):
                raise ValueError('Prédictions TEST incompatibles avec les partitions')
        if p.shape!=(len(idx),y.shape[1]) or not np.isfinite(p).all() or p.min()<0 or p.max()>1 or (folds[idx]!=-1).any():
            raise ValueError('Prédictions OOF invalides ou doublons')
        probabilities[idx]=p; predictions[idx]=(p>=thresholds).astype(np.int8); folds[idx]=f-1
        rows.append({'fold':f,'test_n':len(idx),'patient_overlap':0})
    if (folds<0).any():
        raise ValueError('OOF incomplet')
    np.savez_compressed(output,cohort_indices=np.arange(n),ecg_ids=ids,patient_ids=patients,
                        folds=folds,y_true=y,probabilities=probabilities,predictions=predictions)
    tp=((y==1)&(predictions==1)).sum(axis=0)
    fp=((y==0)&(predictions==1)).sum(axis=0)
    fn=((y==1)&(predictions==0)).sum(axis=0)
    f1=2*tp/np.maximum(2*tp+fp+fn,1)
    report={'protocol':protocol,'sampling_rate_hz':100,'n_folds':5,'n_loaded_retained_records':n,
            'reconstructed_from_saved_fold_predictions':True,'no_new_inference':True,
            'oof_metrics':{'f1_macro':float(f1.mean()),'f1_per_class':dict(zip(['NORM','MI','STTC','CD','HYP'],f1.tolist()))},
            'fold_checks':rows,'confidence_intervals_recomputed':False}
    summary.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"Métadonnées PTB inter reconstruites : {n} ECG, macro-F1={f1.mean():.6f}")
