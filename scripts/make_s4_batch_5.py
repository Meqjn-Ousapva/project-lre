# -*- coding: utf-8 -*-
"""Build data/probe1000b_labels/s4_batch_5.json from a compact label table."""
import json
import os

# "# Q1 Q2 Q3"
TABLE = """
801 A C A
802 C C C
803 A C A
804 A B C
805 B C C
806 C C C
807 C C C
808 C C C
809 C C C
810 A C A
811 C C C
812 C C C
813 A C C
814 C B C
815 C C C
816 C C C
817 C C C
818 B C C
819 C C C
820 C C C
821 C C C
822 C C C
823 C C C
824 C B C
825 C B C
826 B C C
827 C C C
828 C C C
829 C C C
830 B C C
831 C C C
832 A C A
833 C B C
834 C C C
835 B C C
836 C C C
837 C C C
838 B C C
839 C B C
840 C B C
841 C C C
842 C B C
843 C C C
844 C C C
845 B C C
846 C C C
847 B C C
848 C C C
849 C C C
850 C C C
851 C C C
852 C B C
853 C C C
854 C C C
855 A C A
856 A C A
857 C C C
858 B C C
859 C C C
860 A B C
861 C C C
862 C C C
863 C C C
864 C C C
865 C B C
866 A C C
867 C A C
868 C C C
869 A B B
870 C A C
871 C C C
872 C C C
873 C C C
874 C C C
875 C C C
876 C C C
877 B C C
878 C C C
879 B C C
880 A C C
881 C C C
882 C C C
883 B C C
884 C C C
885 A B A
886 B C C
887 B C C
888 C B C
889 C C C
890 C B C
891 B C C
892 C C C
893 C C C
894 B C C
895 C C C
896 C C C
897 A C B
898 C C C
899 C C C
900 C B C
901 C C C
902 C C C
903 C B C
904 C C C
905 C C C
906 A C B
907 C C C
908 C C C
909 C C C
910 C B C
911 C C C
912 C C C
913 C C C
914 C C C
915 B C C
916 B B C
917 C C C
918 C C C
919 C C C
920 C C C
921 A B C
922 C C C
923 B C C
924 C B C
925 C C C
926 A B A
927 B C C
928 A B A
929 A C C
930 C C C
931 B C C
932 C B C
933 A B C
934 C C C
935 A C A
936 C C C
937 C C C
938 C C C
939 B C C
940 C B C
941 C C C
942 C B C
943 C B C
944 C C C
945 A C B
946 C C C
947 A C B
948 C C C
949 C C C
950 C C C
951 C C C
952 C C C
953 C C C
954 C B C
955 C C C
956 C C C
957 C C C
958 C C C
959 A B C
960 C C C
961 A B B
962 C C C
963 C A C
964 C C C
965 C C C
966 C B C
967 C C C
968 C B C
969 C C C
970 C C C
971 C B C
972 C C C
973 C C C
974 A B C
975 B C C
976 B C C
977 C C C
978 C C C
979 C A C
980 C C C
981 C C C
982 C B C
983 C C C
984 C B C
985 C C C
986 C A C
987 C A C
988 C C C
989 C C C
990 C B C
991 C C C
992 C C C
993 C C C
994 B C C
995 B C C
996 C C C
997 C A C
998 A C B
999 A C C
1000 C C C
"""


def main():
    src = json.load(open("data/probe1000/batch_5.json", encoding="utf-8"))
    rows = [ln.split() for ln in TABLE.strip().splitlines()]
    assert len(rows) == len(src) == 200, (len(rows), len(src))
    out = []
    for (idx, q1, q2, q3), item in zip(rows, src):
        assert int(idx) == item["#"], (idx, item["#"])
        out.append({"#": int(idx), "Q1": q1, "Q2": q2, "Q3": q3})
    os.makedirs("data/probe1000b_labels", exist_ok=True)
    path = "data/probe1000b_labels/s4_batch_5.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote", path, len(out))


if __name__ == "__main__":
    main()
