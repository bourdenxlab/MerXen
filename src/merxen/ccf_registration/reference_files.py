"""Pinned public inputs of the CCF reference: url, relative path, bytes, md5.

Sources: Allen Brain Cell Atlas (CCF 2020 annotation; MERFISH data of Yao et
al. 2023 and Zhang et al. 2023), Allen CCFv3 cortical coordinates (2017) and
the Blue Brain Project CCF-aligned Nissl volume (Zenodo 15176439). Allen data
are for non-commercial use under the Allen Institute terms.
"""

from typing import Final

CCF_FILES: Final[tuple[tuple[str, str, int, str], ...]] = (
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/image_volumes/Allen-CCF-2020/20250331/annotation_10.nii.gz",  # noqa: E501
        "allen_ccf_2020/annotation_10.nii.gz",
        27539347,
        "84735b65980bd862cde8c2cb4e8560a7",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/image_volumes/Allen-CCF-2020/20250331/annotation_25.nii.gz",  # noqa: E501
        "allen_ccf_2020/annotation_25.nii.gz",
        3629676,
        "fa13b99f75a1beacdc4b2df6cc123cb4",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Allen-CCF-2020/20230630/views/parcellation_to_parcellation_term_membership_acronym.csv",  # noqa: E501
        "allen_ccf_2020/parcellation_to_parcellation_term_membership_acronym.csv",
        22261,
        "3e415e67f7089192bbce62bf9aac7bd1",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Allen-CCF-2020/20230630/views/parcellation_to_parcellation_term_membership_color.csv",  # noqa: E501
        "allen_ccf_2020/parcellation_to_parcellation_term_membership_color.csv",
        30465,
        "2b143fe11b8ac05c2503fd24a4928a01",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Allen-CCF-2020/20230630/views/parcellation_to_parcellation_term_membership_name.csv",  # noqa: E501
        "allen_ccf_2020/parcellation_to_parcellation_term_membership_name.csv",
        75830,
        "6e05ccc3308fbb9bf567c5a3dd8b1402",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Zhuang-ABCA-1/20241115/views/cell_metadata_with_cluster_annotation.csv",  # noqa: E501
        "zhuang/Zhuang-ABCA-1/cell_metadata_with_cluster_annotation.csv",
        871047338,
        "c0b18b3c7f9df5ab7ed074c2425a911f",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Zhuang-ABCA-1-CCF/20230830/ccf_coordinates.csv",  # noqa: E501
        "zhuang/Zhuang-ABCA-1/ccf_coordinates.csv",
        220766326,
        "ac72abb78ecd1a03edd2118ec011ea83",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Zhuang-ABCA-2/20241115/views/cell_metadata_with_cluster_annotation.csv",  # noqa: E501
        "zhuang/Zhuang-ABCA-2/cell_metadata_with_cluster_annotation.csv",
        376180083,
        "f2c9e2e6a9b279827d9b3c06f068be85",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Zhuang-ABCA-2-CCF/20230830/ccf_coordinates.csv",  # noqa: E501
        "zhuang/Zhuang-ABCA-2/ccf_coordinates.csv",
        89087322,
        "43ac7bdd125c068d63f44444b2713b9a",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Zhuang-ABCA-3/20241115/views/cell_metadata_with_cluster_annotation.csv",  # noqa: E501
        "zhuang/Zhuang-ABCA-3/cell_metadata_with_cluster_annotation.csv",
        489287971,
        "52c620d60a40e04005531a51f9f17559",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Zhuang-ABCA-3-CCF/20230830/ccf_coordinates.csv",  # noqa: E501
        "zhuang/Zhuang-ABCA-3/ccf_coordinates.csv",
        132290292,
        "84193b80d49ec9a2fa32f0aee74b9ca5",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Zhuang-ABCA-4/20241115/views/cell_metadata_with_cluster_annotation.csv",  # noqa: E501
        "zhuang/Zhuang-ABCA-4/cell_metadata_with_cluster_annotation.csv",
        50545200,
        "4e36257662374c673f4f37405ff0edbd",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Zhuang-ABCA-4-CCF/20230830/ccf_coordinates.csv",  # noqa: E501
        "zhuang/Zhuang-ABCA-4/ccf_coordinates.csv",
        13750526,
        "bc5e785cd5f49ba8b6d233dd8842f368",
    ),
    (
        "https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/cortical_coordinates/ccf_2017/laplacian_10.nrrd",  # noqa: E501
        "cortical_coordinates_2017/laplacian_10.nrrd",
        443977502,
        "2f726883d951409f20cd833b0c62c39a",
    ),
    (
        "https://zenodo.org/api/records/15176439/files/ara_bbp_nisslCOR_25.nrrd/content",  # noqa: E501
        "bbp_nissl/ara_bbp_nisslCOR_25.nrrd",
        112683203,
        "4a457f565f08a58f430d90a6994e2fea",
    ),
    (
        "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/MERFISH-C57BL6J-638850-CCF/20231215/views/cell_metadata_with_parcellation_annotation.csv",  # noqa: E501
        "merfish_638850/cell_metadata_with_parcellation_annotation.csv",
        1606515935,
        "51dda47ab139e91357bc09bc4e12c073",
    ),
)
