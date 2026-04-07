#!/usr/bin/env bash

IFS=',' #setting comma as delimiter
TRAIN_ARGS=$@
read -a strarr <<< $TRAIN_ARGS

GIT_COMMIT_ID=${strarr[0]}

echo "========== GIT_COMMIT_ID: "$GIT_COMMIT_ID


IFS=$' \t\n' # 将IFS恢复默认

WORKSPACE="/code"

cd ${WORKSPACE}
git config --global user.email "xujianyun.xjy@alibaba-inc.com"
git config --global user.name "xujianyun.xjy"

GIT_NAME=$(git config user.name)
GIT_EMAIL=$(git config user.email)
echo "========== GIT_NAME: "${GIT_NAME}
echo "========== GIT_EMAIL: "${GIT_EMAIL}

git pull --recurse-submodules
git reset --recurse-submodules --hard ${GIT_COMMIT_ID}

current_commit_id=$(git rev-parse HEAD)

if [ "${GIT_COMMIT_ID}" = "${current_commit_id}" ]; then
    echo "Git reset operation succeed!"
else
    echo "Git reset operation failed!"
    exit -1
fi
